"""Short paired training prefixes on releases 0.25.0 and 0.26.0. No production config is modified."""

import argparse
import hashlib
import math
from pathlib import Path
import random
import time
import tomllib

import torch
import torch.nn.functional as F

from experiments.gated.optimization import EMA, optimizer_of
from training import common, data, evaluate, tokenizer, train
from training.model import autocast, build, sizes

REFERENCE = "gated"
ARMS = (REFERENCE, "legacy", "sat", "dynamic", "no_value", "muon", "higher_lr")
BPE = "52c65ec282ded8ca3cfe57979194bc56385b3e85c02e975b4b8be1d1abbf4ffe"
BPE_026 = "07dc673950c59ad2fb457e589692bbd2635081e082dae8fe4c5a41dbde2c7091"
STEPS = 600


def recipe(size):
    def read(stem):
        return tomllib.loads((common.HERE / f"configs/qwen3-{stem}.toml").read_text(encoding="utf-8"))
    cfg = read("s-c-e10" if size == "4xs" else size + "-c-e10")
    if size == "4xs":
        cfg["model"] = read("4xs")["model"]
    return cfg


def inputs(cfg, tok, seed, steps, tiny):
    """Pack once. Use fixed validation records selected independently of the training seed."""
    context, rows, valid = cfg["model"]["context"], [], {}
    for lang in cfg["data"]["languages"]:
        texts = common.records(lang, "train")
        if tiny:
            texts = texts[:128]
        train_set = data.fitting(data.encode(tok, lang, "train", texts=texts), context)
        for rec in train_set:
            rec.starts = []
        rows.extend(train_set)
        pool = common.records(lang, "valid")
        samples = random.Random("screen-025-" + lang).sample(pool, 8 if tiny else 512)
        valid[lang, "valid"] = data.fitting(data.encode(tok, lang, "valid", texts=samples), context)
    eos = data.eos_id(tok)
    packed, _ = data.packed(rows, context, eos, seed, 0, tok, cfg["data"]["layouts"])
    count = steps * cfg["train"]["batch"]
    if len(packed) < count:
        raise ValueError("the requested prefix exceeds one epoch")
    tensor = packed[:count, :96 if tiny else context].contiguous()
    sets, cats = evaluate.in_layout(valid, tok, "chat", context)
    return tensor, sets, cats


def candidate(cfg, key, vocab, eos, seed, device):
    m = cfg["model"]
    if key == "legacy":
        m = dict(m, arch="qwen3")
    net = build(dict(cfg, model=m), vocab, eos, seed)
    if key in ("sat", "dynamic", "no_value", "sat_lr"):
        from experiments.gated.architecture import transform
        net = transform(net, "sat" if key == "sat_lr" else key)
    net = net.to(device).train()
    t = cfg["train"]
    if key == "muon":
        opt = optimizer_of(net, t, "muon")
    else:
        opt = train.optimizer_of(net, t)
    for group in opt.param_groups:
        group["screen_lr"] = group["lr"] * (1.2 if key in ("higher_lr", "sat_lr") else 1.)
    return net, opt


def window(net, opt, batches, start, t, eos, decoder=None):
    """Same masked training objective. This prefix precedes decay for every tested schedule."""
    if decoder is None:
        decoder = net.model
    losses = []
    for i, batch in enumerate(batches, start):
        labels = batch.masked_fill(batch < 0, -100)
        ids = batch.masked_fill(batch < 0, eos)
        for group in opt.param_groups:
            group["lr"] = group["screen_lr"] * min(1., (i + 1) / t["warmup"])
        with autocast(batch.device):
            hidden = decoder(input_ids=ids, use_cache=False).last_hidden_state
            targets = labels[:, 1:]
            keep = targets != -100
            logits = net.lm_head(hidden[:, :-1][keep]).float()
            loss = F.cross_entropy(logits, targets[keep])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), t["clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        n = keep.sum()
        losses.append(torch.stack([loss.detach().double() * n, n]))
        del logits, hidden
    total, seen = torch.stack(losses).sum(0).tolist()
    if not math.isfinite(total) or seen == 0:
        raise ValueError(f"non-finite or empty window after {start}")
    return total / seen, int(seen)


def validate(net, valid, cats, eos):
    scores, _ = evaluate.evaluate(net, valid, eos, cats, layout="chat")
    out = scores["valid/mean"]
    if not all(math.isfinite(out[k]) for k in ("accuracy", "bpc_answers")):
        raise ValueError("invalid validation score")
    return out


def run(a):
    device = torch.device("cpu" if a.cpu else "cuda")
    if len(set(a.arms)) != len(a.arms) or a.arms[0] != REFERENCE:
        raise ValueError("use unique candidates with gated first")
    cfg = recipe(a.size)
    m, t = cfg["model"], cfg["train"]
    if m["arch"] != "value_gated":
        raise ValueError("unexpected control architecture")
    if a.cpu:
        t.update(warmup=2, batch=2)
    torch.backends.cuda.matmul.allow_tf32 = True
    steps, width = (4, 1) if a.cpu else (STEPS, 30)
    ds = common.dataset(cfg["data"]["languages"])
    if ds["version"] != a.release:
        raise ValueError(f"requires dataset {a.release}")
    expected = BPE if a.release == "0.25.0" else BPE_026
    name = tokenizer.for_config(cfg, ds["version"])
    if common.sha256(common.TOKENIZERS / name / "tokenizer.json") != expected:
        raise ValueError("unexpected tokenizer")
    tok = tokenizer.load(name)
    eos = data.eos_id(tok)
    path = a.out / "metrics.json"
    if path.exists():
        previous = common.read_json(path)
        if previous.get("complete"):
            raise FileExistsError(path)
    a.out.mkdir(exist_ok=True, parents=True)
    stats = dict(complete=False, source=common.git()["commit"], size=a.size, seed=a.seed,
                 cpu=a.cpu, steps=steps, data=ds, tokenizer=expected, cfg=cfg,
                 environment=common.environment(), arms=a.arms, models={})
    print("packing", a.size, a.seed, a.arms, flush=True)
    tensor, valid, cats = inputs(cfg, tok, a.seed, steps, a.cpu)
    stats.update(packed=hashlib.sha256(tensor.numpy()).hexdigest(),
                 targets=int((tensor[:, 1:] >= 0).sum()),
                 valid={lang: len(v) for (lang, _), v in valid.items()})
    batches = tensor.long().to(device).split(t["batch"])
    models, decoders = {}, {}
    d = m["hidden_size"]
    cap = d * (tok.get_vocab_size() + 1) + m["layers"] * (
        4 * d * d + 3 * d * m["ffn"] + 2 * d + 2 * m["head_dim"])
    for key in a.arms:
        net, opt = candidate(cfg, key, tok.get_vocab_size(), eos, a.seed, device)
        params = sizes(net)["total"]
        if params > cap:
            raise ValueError(f"{key} exceeds {cap} parameters")
        stats["models"][key] = dict(parameters=params, windows=[], rates=[g["screen_lr"] for g in opt.param_groups])
        models[key] = net, opt
        if key == "compiled":
            # Use the original weights for eval and state access. The first timing
            # window includes lazy compilation, including backward.
            decoders[key] = torch.compile(net.model, backend="eager" if a.cpu else "inductor",
                                          dynamic=False, fullgraph=True)

    def write():
        tmp = path.with_suffix(".tmp")
        common.write_json(tmp, stats)
        tmp.replace(path)

    def sync():
        if not a.cpu:
            torch.cuda.synchronize()

    # Downsample the EMA to window endpoints so no averaging work enters timing.
    ema = EMA(models[REFERENCE][0], decay=.99 ** width)
    stats["ema"] = {"interval": width, "decay": ema.decay}
    order = a.arms[a.seed:] + a.arms[:a.seed]
    for start in range(0, steps, width):
        end = start + width
        for key in order:
            net, opt = models[key]
            sync()
            tic = time.perf_counter()
            loss, count = window(net, opt, batches[start:end], start, t, eos,
                                     decoder=decoders.get(key))
            sync()
            seconds = time.perf_counter() - tic
            row = stats["models"][key]
            row["windows"].append(dict(step=end, loss=loss, tokens=count, seconds=seconds))
        ema.update(models[REFERENCE][0])
        order = order[1:] + order[:1]
        if end in (steps // 2, steps):
            for key, (net, _) in models.items():
                stats["models"][key][str(end)] = validate(net, valid, cats, eos)
            with ema.average_parameters(models[REFERENCE][0]):
                stats["ema"][str(end)] = validate(models[REFERENCE][0], valid, cats, eos)
        print(end, "/", steps, {k: round(v["windows"][-1]["loss"], 4)
                               for k, v in stats["models"].items()}, flush=True)
        write()
    for row in stats["models"].values():
        warm = row["windows"][1:]
        if sum(w["tokens"] for w in row["windows"]) != stats["targets"]:
            raise ValueError("unequal token counts")
        row["tokens_s"] = sum(w["tokens"] for w in warm) / sum(w["seconds"] for w in warm)
    stats["complete"] = True
    write()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=("4xs", "s", "m", "l"))
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("out", type=Path)
    parser.add_argument("--arms", nargs="+", choices=(*ARMS, "sat_lr", "compiled"), default=list(ARMS))
    parser.add_argument("--release", choices=("0.25.0", "0.26.0"), default="0.25.0")
    parser.add_argument("--cpu", action="store_true", help="four tiny updates to test the pipeline only")
    run(parser.parse_args())
