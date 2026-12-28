"""Run one 0.26.0 ten-epoch confirmation with production packing, optimizer, chat and benchmark."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import time
import tomllib
from unittest.mock import patch

import torch
import torch.nn.functional as F

from training import bench, common, data, evaluate, tokenizer, train
from training.chat_phase import lr_schedule, replay_sample
from training.model import autocast, build, sizes

BPE = "07dc673950c59ad2fb457e589692bbd2635081e082dae8fe4c5a41dbde2c7091"
ARMS = ("base", "rate", "sat")


def recipe(size, arm):
    def read(stem):
        path = common.HERE / f"configs/qwen3-{stem}.toml"
        return tomllib.loads(path.read_text(encoding="utf-8"))

    cfg = read("l-c-e10" if size == "4xs" else size + "-c-e10")
    if size == "4xs":
        cfg["model"] = read("4xs")["model"]
    cfg["model"]["selective_values"] = arm == "sat"
    cfg["train"]["lr"] = .001 if arm == "base" else .0012
    return cfg


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().numpy()).hexdigest()


@contextmanager
def observe_chat(record, limit):
    """Observe after instruction insertion, including the actual assistant loss mask."""
    pack = data.packed
    seen = []

    def capture(*args, **kwargs):
        ids, fill, masks = pack(*args, **kwargs)
        seen.append((ids, masks))
        return ids, fill, masks

    with patch.object(data, "packed", capture):
        yield
    (ids, masks), = seen
    record.update(ids=digest(ids[:limit]), masks=digest(masks[:limit]))


def read_sets(cfg, tok, tiny):
    rows, checks = [], {}
    context = cfg["model"]["context"]
    for lang in cfg["data"]["languages"]:
        for split in common.SPLITS:
            texts = common.records(lang, split)
            if tiny:
                texts = texts[:32 if split == "train" else 4]
            encoded = data.encode(tok, lang, split, texts=texts)
            if split == "train":
                for rec in encoded:
                    rec.starts = []
                rows.extend(encoded)
            else:
                checks[lang, split] = data.fitting(encoded, context)
    return rows, checks


def phase(net, opt, rows, tok, eos, cfg, seed, total, log, tiny):
    t, chat, ctx = cfg["train"], cfg["chat"], cfg["model"]["context"]
    budget = chat.get("refinement")
    target = 2 if tiny else max(1, round(chat["share"] * total))
    rate = chat.get("lr", t["lr"] * .1)
    result = {"lr": rate}
    fitted = data.fitting(rows, ctx)
    with observe_chat(result, target * t["batch"]):
        steps, tokens = train.chat_phase(net, opt, fitted, tok, eos, ctx, seed + 7919, target, t,
                                         lambda _: rate, log, total, t["epochs"], 0)
    result.update(steps=steps, tokens=tokens)
    if budget:
        languages = cfg["data"]["languages"]
        replay = []
        for lang in languages:
            pool = [r for r in rows if r.lang == lang]
            replay.extend(replay_sample(pool, seed, lang, min(len(pool), budget["replay_per_language"])))
        replay = data.fitting(replay, ctx)
        extra = 2 if tiny else budget["steps"]
        rt = dict(t, batch=budget["batch"])
        stats = {}
        with observe_chat(stats, extra * rt["batch"]):
            done, n = train.chat_phase(net, train.optimizer_of(net, rt), replay, tok, eos, ctx,
                                       seed + 7919, extra, rt, lr_schedule(budget["lr"], extra),
                                       log, total + steps, t["epochs"], 0, instruction_rate=chat["instruction_rate"],
                                       languages=languages)
        result["refinement"] = dict(stats, steps=done, tokens=n)
    return result


def run(a):
    device = torch.device("cpu" if a.cpu else "cuda")
    cfg = recipe(a.size, a.arm)
    t, m, d = cfg["train"], cfg["model"], cfg["data"]
    if a.cpu:
        t.update(epochs=1, batch=2, warmup=1)
    ds = common.dataset(d["languages"])
    if ds["version"] != "0.26.0" or len(ds["sha256"]) != 18:
        raise ValueError("expected the six-language 0.26.0 release")
    name = tokenizer.for_config(cfg, ds["version"])
    if common.sha256(common.TOKENIZERS / name / "tokenizer.json") != BPE:
        raise ValueError("wrong tokenizer")
    tok = tokenizer.load(name)
    eos = data.eos_id(tok)
    ctx = m["context"]
    items = bench.items()
    if len(items) != 977:
        raise ValueError("benchmark changed, use the study revision")
    a.out.mkdir(exist_ok=True, parents=True)
    path = a.out / "metrics.json"
    if path.exists() and common.read_json(path)["complete"]:
        raise FileExistsError(path)
    report = dict(complete=False, source=common.git()["commit"], size=a.size, seed=a.seed,
                  arm=a.arm, cpu=a.cpu, environment=common.environment(), cfg=cfg, data=ds, tokenizer=BPE,
                  bench_hash=hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest(),
                  epochs=[])

    def save():
        tmp = path.with_suffix(".tmp")
        common.write_json(tmp, report)
        tmp.replace(path)

    def now():
        if not a.cpu:
            torch.cuda.synchronize()
        return time.perf_counter()

    torch.backends.cuda.matmul.allow_tf32 = True
    print(a.size, a.seed, a.arm, "packing", flush=True)
    started = now()
    rows, checks = read_sets(cfg, tok, a.cpu)
    training = data.fitting(rows, ctx)
    counts = [3] if a.cpu else train.step_counts(
        lambda e: data.packed_count(training, ctx, a.seed, e, tok, d["layouts"]), t["batch"], t["epochs"])
    total = sum(counts)
    print("steps", total, flush=True)
    net = build(cfg, tok.get_vocab_size(), eos, a.seed).train().to(device)
    opt = train.optimizer_of(net, t)
    decoder = train.text_decoder(net, total)
    report.update(parameters=sizes(net), steps=total, setup_s=now()-started)
    chat_sets, cats = evaluate.in_layout(checks, tok, "chat", ctx)

    def valid():
        stats, _ = evaluate.evaluate(net, chat_sets, eos, cats, tok=tok, layout="chat")
        return {key: stats[key] for key in ("valid/mean", "probe/mean")}

    step = 0
    for epoch, count in enumerate(counts):
        packed, _ = data.packed(training, ctx, eos, a.seed, epoch, tok, d["layouts"])
        if a.cpu:
            packed = packed[:count * t["batch"], :96].contiguous()
        row = dict(epoch=epoch + 1, packed=digest(packed), tokens=int((packed[:, 1:] >= 0).sum()),
                   steps=count, train_s=0., windows=[])
        report["epochs"].append(row)
        batches = packed.long().to(device).split(t["batch"])
        if count != len(batches):
            raise ValueError("bad step count")
        net.train()
        seen = 0
        for start in range(0, count, 200):
            losses = []
            tic = now()
            for batch in batches[start:start + 200]:
                labels = batch.masked_fill(batch < 0, -100)
                ids = batch.masked_fill(batch < 0, eos)
                for group in opt.param_groups:
                    group["lr"] = train.lr_at(step, total, t)
                with autocast(device):
                    forward = decoder if len(batch) == t["batch"] else net.model
                    hidden = forward(input_ids=ids, use_cache=False).last_hidden_state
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
                step += 1
                del logits, hidden
            loss_sum, n = torch.stack(losses).sum(0).tolist()
            if not math.isfinite(loss_sum) or not n:
                raise ValueError(f"invalid loss at {step}")
            elapsed = now() - tic
            seen += int(n)
            row["train_s"] += elapsed
            row["windows"].append(dict(step=step, loss=loss_sum / n, tokens=int(n), seconds=elapsed))
            print(step, "/", total, "loss", round(loss_sum / n, 4), flush=True)
            save()
        if seen != row["tokens"]:
            raise ValueError("token count mismatch")
        del batches
        row.update(valid())
        print("epoch", epoch+1, "accuracy", row["valid/mean"]["accuracy"], flush=True)
        save()
    tic = now()
    report["chat"] = phase(net, opt, rows, tok, eos, cfg, a.seed, total, a.out/"chat.jsonl", a.cpu)
    report["chat_s"] = now() - tic
    report["final"] = valid()
    if not a.cpu:
        prompts = [data.chat_prompt(bench.chat_messages(i)) for i in items]
        answers, ended = bench.generate_chat(net, tok, eos, tok.token_to_id(common.END), prompts, batch=64)
        scores = bench.score(items, answers, ended)
        report["bench"] = dict(bench.totals(scores), ended=sum(ended))
        common.write_json(a.out / "answers.json", dict(answers=answers, ended=ended))
    report.update(complete=True, wall_s=now()-started)
    save()
    print("complete", report["final"]["valid/mean"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=("s", "m", "l", "4xs"))
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cpu", action="store_true")
    run(parser.parse_args())
