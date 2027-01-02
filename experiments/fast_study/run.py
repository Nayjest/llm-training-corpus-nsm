"""Matched training windows on the 0.23.0 release with the repository's optimizer and packing."""

import argparse
import gc
import hashlib
import math
import time
import tomllib
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from experiments.fast_study import alternative, model, structural
from training import bench, common, data, evaluate, tokenizer, train
from training.model import autocast, build, export

ROOT = Path(__file__).parent
BPE = "a4c77c4c02c7fac7182c5301c59ceca33c6937f9ddb18dfa3368195e361ec3ca"
SIZES = ("4xs", "3xs", "2xs", "xs", "s", "m", "l")
CONTROLS = ("q", "packed", "value1")
CANDIDATES = ("reference", "taper", "factor", "parallel", "attnres", "recursive", "gated", "shift", "value0")


EXTRA = ("hybrid", "factor_value", "fixed", "disabled")
VALUE_TRIALS = ("value_decay", "value_gated", "value_depth")
MIX_SCREEN = CONTROLS + ("reference", "parallel", "factor") + EXTRA


def recipe(size):
    # All seven shapes use C's exact text, layouts, update schedule and chat phase.
    def read(stem):
        return tomllib.loads(common.config_path(stem).read_text(encoding="utf-8"))
    cfg = read("s-c-e10")
    cfg["model"] = read(size + ("-c-e10" if size in ("s", "m", "l") else ""))["model"]
    # This study predates the Value + Gated default. Keep its controls and
    # archived recipe fixed when loading current model shapes.
    cfg["model"]["arch"] = "qwen3"
    # The archived 0.23.0 runs used four languages and no early LR boost.
    cfg["data"]["languages"] = ["en", "es", "pl", "uk"]
    cfg["train"].pop("early_lr_boost", None)
    cfg.pop("books", None)         # nor long book rows (#612)
    cfg["name"] = f"fast-{size}"
    return cfg


def decay_scale(progress):
    """Reduce first-layer mixing from 100% to 50% over text epochs 6 to 9."""
    phase = min(1., max(0., (progress - .5) / .4))
    return .75 + .25 * math.cos(math.pi * phase)


@contextmanager
def observe_chat(row, count):
    """Hash the actual input rows and assistant masks consumed by the trainer."""
    pack = data.packed

    def capture(*args, **kwargs):
        ids, fill, masks = pack(*args, **kwargs)
        if len(ids) < count or len(masks) != len(ids):
            raise ValueError("Incomplete chat stream")
        row["chat_hashes"] = {
            k: hashlib.sha256(x[:count].contiguous().numpy()).hexdigest()
            for k, x in (("ids_sha256", ids), ("mask_sha256", masks))
        }
        return ids, fill, masks

    with patch.object(data, "packed", capture):
        yield


def make(cfg, vocab, eos, seed, arm):
    if arm in VALUE_TRIALS:
        net = model.build(cfg, vocab, eos, seed, "value1")
        if arm == "value_decay":
            return net
        return (alternative if arm == "value_depth" else structural).transform(net, arm)
    if arm in ("q", "packed"):
        m = dict(cfg["model"], arch="qwen3", backend="native" if arm == "q" else "packed")
        return build(dict(cfg, model=m), vocab, eos, seed)
    if arm in ("value1", "value0", "disabled"):
        net = model.build(cfg, vocab, eos, seed, "value1")
        if arm != "value1":
            with torch.no_grad():
                for block in net.model.layers[1:]:
                    block.mix.zero_()
                    if arm == "disabled":
                        block.mix.requires_grad_(False)
        return net
    net = model.build(cfg, vocab, eos, seed, "packed")
    if arm == "reference":
        return net
    if arm in ("parallel", "attnres", "hybrid", "fixed", "factor_value"):
        return alternative.transform(net, arm)
    return structural.transform(net, arm)


def records(cfg, tok, tiny):
    context = cfg["model"]["context"]
    train_set, tests = [], {}
    for lang in cfg["data"]["languages"]:
        types = {} if tiny else data.types(lang)
        for split in common.SPLITS:
            texts = None
            if tiny:
                lines = common.records(lang, split)
                n = 256 if split == "train" else 24
                texts = lines[::max(1, len(lines) // n)][:n]
            recs = data.fitting(data.encode(tok, lang, split, types, texts), context)
            if split == "train":
                for rec in recs:
                    rec.starts = []
                train_set.extend(recs)
            else:
                tests[lang, split] = recs
    return train_set, tests


def train_window(model, opt, batches, start, total, t, eos):
    losses = []
    for i, batch in enumerate(batches, start):
        labels = batch.masked_fill(batch < 0, -100)
        ids = batch.masked_fill(batch < 0, eos)
        for group in opt.param_groups:
            group["lr"] = train.lr_at(i, total, t)
        with autocast(batch.device):
            hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
            targets = labels[:, 1:]
            keep = targets != -100
            logits = model.lm_head(hidden[:, :-1][keep]).float()
            loss = F.cross_entropy(logits, targets[keep])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        n = keep.sum()
        losses.append(torch.stack([loss.detach().double() * n, n]))
        del logits, hidden
    loss_sum, targets = torch.stack(losses).sum(0).tolist()
    if not math.isfinite(loss_sum):
        raise ValueError(f"nonfinite loss near {start}")
    return loss_sum / targets, int(targets)


def run(a):
    device = torch.device("cpu" if a.mode == "cpu" else "cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    full = a.mode == "full"
    tiny = a.mode == "cpu"
    arms = a.arms or (CONTROLS if full else CONTROLS[:2] if a.mode == "timing" else CONTROLS + CANDIDATES)
    if a.challenger:
        if not (full or tiny) or a.arms or a.keep_packed:
            raise ValueError("--challenger needs full or CPU mode and no other arm or export flags")
        arms = tuple(a.challenger)
        if len(set(arms)) != len(arms):
            raise ValueError("Challengers must be unique")
    elif len(arms) != len(set(arms)) or arms[0] != "q":
        raise ValueError("Provide unique arms starting with q")
    cfg = recipe(a.size)
    t = cfg["train"]
    if tiny:
        t.update(batch=2, warmup=4)
    dataset = common.dataset(cfg["data"]["languages"])
    if dataset["version"] != "0.23.0":
        raise ValueError("Expected 0.23.0")
    name = tokenizer.for_config(cfg, dataset["version"])
    if common.sha256(common.TOKENIZERS / name / "tokenizer.json") != BPE:
        raise ValueError("Different tokenizer")
    tok = tokenizer.load(name)
    eos = data.eos_id(tok)
    prompts = ROOT / "prompts.json"
    d = dict(mode=a.mode, source=common.git()["commit"], size=a.size, seed=a.seed, arms=arms, data=dataset,
             tokenizer=BPE, prompts=common.sha256(prompts), environment=common.environment(), cfg=cfg,
             complete=False, packed=[], models={})
    path = a.out / "metrics.json"
    if path.exists():
        old = common.read_json(path)
        if any(old[k] != d[k] for k in ("mode", "size", "seed", "source", "data", "tokenizer", "prompts", "cfg")) or (
                list(arms) != old["arms"]):
            raise ValueError(f"Use a fresh output directory for {a.out}")
        if old["complete"]:
            print("Already completed", path)
            return
    a.out.mkdir(exist_ok=True, parents=True)

    def write():
        tmp = path.with_suffix(".tmp")
        common.write_json(tmp, d)
        tmp.replace(path)

    def sync():
        if not tiny:
            torch.cuda.synchronize()

    write()
    train_set, tests = records(cfg, tok, tiny)
    d["train_records"] = len(train_set)
    context, layouts = cfg["model"]["context"], cfg["data"]["layouts"]
    counts = [math.ceil(data.packed_count(train_set, context, a.seed, e, tok, layouts) / t["batch"])
              for e in range(t["epochs"] if full else 1)]
    # The GPU screen is a prefix of the full recipe, with decay far beyond the cutoff.
    if not full:
        counts = [{"screen": 360, "timing": 100, "cpu": 12}[a.mode]]
    total = sum(counts) if full or tiny else counts[0] + 15000
    d.update(steps=sum(counts), schedule_steps=total)
    models, opts = {}, {}
    # A follow-up reuses the saved controls for quality, and runs an extra
    # native prefix locally for a same-host throughput comparison.
    calibrate = a.challenger is not None
    trial = any(key in VALUE_TRIALS for key in arms)
    controls = ("q", "packed") if len(arms) > 1 or trial else ("q",)
    if calibrate:
        arms = (*controls, *arms)
    for key in arms:
        net = make(cfg, tok.get_vocab_size(), eos, a.seed, key).train().to(device)
        models[key] = net
        opts[key] = train.optimizer_of(net, t)
        params = sum(p.numel() for p in net.parameters())
        d["models"][key] = dict(parameters=params, windows=[], scores=[])
        if params > d["models"]["q"]["parameters"]:
            raise ValueError(f"{key} exceeds the parameter budget")
    print(a.size, "steps", sum(counts), "arms", arms, flush=True)
    gc.collect()
    offset = a.seed % len(models)
    order = list(models)[offset:] + list(models)[:offset]
    base = 0
    for epoch, steps in enumerate(counts, 1):
        packed, fill = data.packed(train_set, context, eos, a.seed, epoch - 1, tok, layouts)
        if not full:
            packed = packed[:steps*t["batch"], :128 if tiny else context].contiguous()
        n = int((packed[:, 1:] >= 0).sum())
        d["packed"].append(dict(sha256=hashlib.sha256(packed.numpy()).hexdigest(), targets=n, steps=steps))
        batches = packed.long().to(device).split(t["batch"])
        del packed
        if steps != len(batches):
            raise ValueError("inconsistent packing")
        width = 1 if tiny else 10 if not full else 20
        for start in range(0, steps, width):
            if calibrate and epoch == 1 and start == (10 if tiny else 100):
                for name in controls:
                    control = d["models"].pop(name)
                    windows = control["windows"][1:]
                    control["targets_s"] = sum(w["tokens"] for w in windows) / sum(w["seconds"] for w in windows)
                    d["calibration" if name == "q" else "packed_calibration"] = control
                    order.remove(name)
                    del models[name], opts[name]
                gc.collect()
                if not tiny:
                    torch.cuda.empty_cache()
            end = min(start + width, steps)
            if "value_decay" in models:
                for block in models["value_decay"].model.layers[1:]:
                    block.mix_scale = decay_scale((base + start) / total)
            for key in order:
                sync()
                tic = time.perf_counter()
                loss, count = train_window(models[key], opts[key], batches[start:end], base + start, total, t, eos)
                sync()
                d["models"][key]["windows"].append(dict(step=base + end, loss=loss, tokens=count,
                                                        seconds=time.perf_counter() - tic))
            order = order[1:] + order[:1]
            if end == width or end % 100 == 0 or end == steps:
                write()
                print(base + end, "/", sum(counts),
                      {k: round(v["windows"][-1]["loss"], 4) for k, v in d["models"].items()}, flush=True)
        base += steps
        del batches
        for key, net in models.items():
            row = d["models"][key]
            windows = row["windows"]
            if sum(w["tokens"] for w in windows) != sum(e["targets"] for e in d["packed"]):
                raise ValueError("unequal targets")
            if full and epoch == len(counts):
                tail = max(1, round(total * cfg["chat"]["share"]))
                log = a.out / f"{key}.jsonl"
                if trial:
                    row["before_chat"] = train.chat_evaluation(net, tests, tok, eos, context)
                    log.write_text("", encoding="utf-8")
                sync()
                tic = time.perf_counter()
                with observe_chat(row, tail * t["batch"]) if trial else nullcontext():
                    updates, trained = train.chat_phase(net, opts[key], train_set, tok, eos, context,
                                                        a.seed + 7919, tail, t, lambda _: t["lr"] * .1,
                                                        log, total, epoch, 0)
                sync()
                row.update(chat_steps=updates, chat_targets=trained, chat_seconds=time.perf_counter() - tic)
            row["train_s"] = sum(w["seconds"] for w in windows)
            row["targets_s"] = sum(w["tokens"] for w in windows[1:]) / sum(w["seconds"] for w in windows[1:])
            if a.mode == "timing":
                continue
            held = tests if full else {k: v for k, v in tests.items() if k[1] == "valid"}
            stats = train.chat_evaluation(net, held, tok, eos, context)
            score = dict(epoch=epoch, **stats)
            if full and epoch == len(counts):
                score["corpus"] = evaluate.evaluate(net, tests, eos, tok=tok)[0]
                answers, ended = bench.generate_chat(net, tok, eos, tok.token_to_id(common.END),
                                                     common.read_json(prompts), batch=96)
                common.write_json(a.out / f"{key}.json", {"answers": answers, "ended": ended})
                score["ended"] = sum(ended)
            if key == "value_decay":
                score["mix_scale"] = net.model.layers[1].mix_scale
            if key in ("value1", "value0", *EXTRA, *VALUE_TRIALS):
                score["mix"] = [block.mix.item() for block in net.model.layers[1:]]
            row["scores"].append(score)
            net.train()
            write()
            print(key, epoch, "valid", round(stats["valid/mean"]["accuracy"], 4), flush=True)
    if not tiny:
        d["peak_allocated"] = torch.cuda.max_memory_allocated()
    if a.keep_packed:
        if not full or "packed" not in arms:
            raise ValueError("Only a full comparison has a final packed checkpoint")
        folder = a.out / "final"
        export(models["packed"], folder)
        train.hf_tokenizer(tok, chat=True).save_pretrained(folder)
        d["export_sha256"] = common.sha256(folder / "model.safetensors")
    d["complete"] = True
    write()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=SIZES)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("out", type=Path)
    parser.add_argument("--mode", choices=("cpu", "timing", "screen", "full"), required=True)
    parser.add_argument("--arms", nargs="+", choices=CONTROLS+CANDIDATES+EXTRA+VALUE_TRIALS)
    parser.add_argument("--challenger", nargs="+", choices=CANDIDATES+EXTRA+VALUE_TRIALS,
                        help="train the candidates and time 100 control steps on the same host")
    parser.add_argument("--keep-packed", action="store_true")
    run(parser.parse_args())
