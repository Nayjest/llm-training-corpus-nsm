"""Share five text epochs between a pair of full vg1 training schedules."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch
import hashlib
import json
import math
from pathlib import Path
import random
import time
import tomllib

import torch

from training import bench, books, common, data, evaluate, tokenizer, train
from training.model import build, sizes
from .schedule import CAP, FORK, Projection, lr_at, mixes


BPE = "e0eed52b244c9067f0359fdf0afab90fdf916ea39204b19a15b832f56dd27ac5"


def recipe(size):
    file = common.HERE / f"configs/qwen3-{size}-c-e10.toml"
    cfg = tomllib.loads(file.read_text(encoding="utf-8"))
    cfg["books"] = common.book_config(cfg)
    cfg["chat"]["instruction_rate"] = common.instruction_rate(cfg)
    if cfg["train"]["lr"] != .001 or cfg["books"].get("chat_questions") or cfg["train"]["epochs"] != 10:
        raise ValueError("the reference recipe changed")
    return cfg


def read(cfg, tok, seed, small):
    d, m, bk = cfg["data"], cfg["model"], cfg["books"]
    ctx = m["context"]
    vocab, rows, checks = {}, [], {}
    for lang in d["languages"]:
        vocab[lang] = set()
        for split in common.SPLITS:
            subset = None
            if small:
                texts = common.records(lang, split)
                subset = random.Random(f"smoke-{lang}-{split}").sample(texts, 512 if split == "train" else 6)
            enc = data.encode(tok, lang, split, texts=subset)
            if split == "train":
                for r in enc:
                    vocab[lang].update(books.words(r.text))
                    r.starts = []
                rows.extend(data.fitting(enc, ctx))
            else:
                checks[lang, split] = data.fitting(enc, ctx)
    corpus = books.load(bk, tok, ctx, vocab)
    schedule = data.BookSchedule(rows, corpus.train, bk, cfg["train"]["epochs"], ctx, seed, tok, d["layouts"])
    evaluation = evaluate.in_layout(checks, tok, "chat", ctx)
    return rows, evaluation, schedule, corpus.meta


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().numpy()).hexdigest()


@contextmanager
def observe_chat(record, limit):
    """The production chat phase inserts instructions into the packed tensors in-place."""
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


def fork_state(net, opt):
    return deepcopy((net.state_dict(), opt.state_dict())), torch.get_rng_state(), (
        torch.cuda.get_rng_state() if next(net.parameters()).is_cuda else None)


def restore(net, opt, state):
    (weights, adam), cpu, cuda = state
    net.load_state_dict(weights)
    opt.load_state_dict(adam)
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state(cuda)


def train_pair(cfg, tok, seed, early, ds, inputs, out, cpu):
    t, d, ctx = cfg["train"], cfg["data"], cfg["model"]["context"]
    rows, (checks, cats), schedule, book_meta = inputs
    eos = data.eos_id(tok)
    device = torch.device("cpu" if cpu else "cuda")
    counts = [1]*10 if cpu else train.step_counts(schedule.count, t["batch"], t["epochs"])
    total = sum(counts)
    net = build(cfg, tok.get_vocab_size(), eos, seed).to(device).train()
    opt = train.optimizer_of(net, t)
    decoder = train.text_decoder(net, total)
    if not cpu and decoder is net.model:
        raise RuntimeError("expected the compiled vg1 text pass")
    r = dict(seed=seed, data=ds, bpe=BPE, cfg=cfg, parameters=sizes(net), early=early,
             books=book_meta, schedule=schedule.meta, steps=total, epochs=[], cpu=cpu, complete=False,
             compiled=decoder is not net.model, environment=common.environment(), source=common.git()["commit"])

    def values():
        return torch.stack(mixes(net)).detach().tolist()

    def save():
        tmp = path.with_suffix(".tmp")
        common.write_json(tmp, r)
        tmp.replace(path)

    def sync():
        if not cpu:
            torch.cuda.synchronize()
        return time.perf_counter()

    def validate():
        metrics, _ = evaluate.evaluate(net, checks, eos, cats, tok=tok, layout="chat")
        return {k: metrics[k] for k in ("valid/mean", "probe/mean")}

    def epoch(e):
        count, step = counts[e], sum(counts[:e])
        ids, _ = schedule.packed(rows, ctx, eos, seed, e, tok, d["layouts"])
        if cpu and schedule.places[e]:
            # Exercise the book path even in the tiny CPU check.
            ids = ids.clone()
            ids[0] = ids[schedule.places[e][0]].clone()
        ids = ids[:count*t["batch"]]
        if cpu:
            ids = ids[:, :32].contiguous()
        summary = dict(packed=digest(ids), targets=int((ids[:, 1:] >= 0).sum()), windows=[], steps=count)
        r["epochs"].append(summary)
        batches = ids.long().to(device).split(t["batch"])
        if count != len(batches):
            raise ValueError("packed count")
        net.train()
        for b in range(0, count, 100):
            loss_sum, targets = [], []
            tic = sync()
            for batch in batches[b:b+100]:
                rate = lr_at(step, counts, t, early)
                for group in opt.param_groups:
                    group["lr"] = rate
                loss, tokens = train.text_loss(net, decoder, batch, t["batch"], eos)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), t["clip"])
                opt.step()
                opt.zero_grad(set_to_none=True)
                targets.append(tokens)
                loss_sum.append(loss.detach().double() * tokens)
                step += 1
            num = torch.stack(targets).sum().item()
            mean_loss = torch.stack(loss_sum).sum().item()/num
            if not math.isfinite(mean_loss):
                raise ValueError("nonfinite loss")
            summary["windows"].append(dict(step=step, lr=rate, loss=mean_loss, tokens=num, seconds=sync()-tic))
            print(arm, step, "/", total, "loss", round(mean_loss, 5), flush=True)
            save()
        if sum(x["tokens"] for x in summary["windows"]) != summary["targets"]:
            raise ValueError("incorrect target count")
        del batches
        if not cpu:
            summary["peak_allocated"] = torch.cuda.max_memory_allocated()
        summary["mix"] = values()
        if not cpu:
            summary.update(validate())
        print(arm, "epoch", e+1, "mix", summary["mix"], flush=True)
        save()

    def finish(folder):
        chat = r["chat"] = {}
        rate = cfg["chat"].get("lr", t["lr"]*.1)
        target = 1 if cpu else max(1, round(total*cfg["chat"]["share"]))
        stats = {}
        log = folder / "chat.jsonl"
        log.write_text("", encoding="utf-8")
        with observe_chat(chat, target*t["batch"]):
            steps, tokens = train.chat_phase(net, opt, rows, tok, eos, ctx, seed+7919, target, t,
                                             lambda _: rate, log, total, len(counts), 0,
                                             instruction_rate=cfg["chat"]["instruction_rate"],
                                             languages=d["languages"], instruction_stats=stats,
                                             instruction_rows=common.INSTRUCTION_ROWS)
        chat.update(steps=steps, tokens=tokens, lr=rate, instructions=stats)
        if not cpu:
            r["final"] = validate()
        net.eval()
        r["mix"] = values()
        if not cpu:
            items = bench.items()
            r["bench_hash"] = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
            prompts = [data.chat_prompt(bench.chat_messages(i)) for i in items]
            answers, ended = bench.generate_chat(net, tok, eos, tok.token_to_id(common.END), prompts, batch=32)
            r["bench"] = dict(bench.totals(bench.score(items, answers, ended)), ended=sum(ended))
            common.write_json(folder/"answers.json", dict(answers=answers, ended=ended))

    arms = ["rate", "both"] if early else ["base", "decay"]
    if seed % 2:
        arms.reverse()
    out.mkdir(parents=True, exist_ok=True)
    arm, path = "prefix", out / "prefix.json"
    if any((out / name / "metrics.json").exists() for name in arms):
        raise FileExistsError("choose a fresh output directory")
    start = sync()
    for e in range(FORK):
        epoch(e)
    r["prefix_s"] = sync()-start
    state = fork_state(net, opt)
    prefix = deepcopy(r)
    first = None
    for i, arm in enumerate(arms):
        if i:
            restore(net, opt, state)
        folder = out / arm
        folder.mkdir(exist_ok=True)
        path = folder / "metrics.json"
        r = deepcopy(prefix)
        r.update(arm=arm, fork_mix=values())
        if r["fork_mix"] != r["epochs"][-1]["mix"]:
            raise ValueError("incorrect fork state")
        bounded = arm in ("decay", "both")
        hook = opt.register_step_post_hook(Projection(mixes(net), counts)) if bounded else None
        start = sync()
        try:
            for e in range(FORK, len(counts)):
                epoch(e)
            finish(folder)
        finally:
            if hook is not None:
                hook.remove()
        if bounded and max(r["mix"]) > CAP:
            raise ValueError("chat violated the limit")
        if first is not None and pair_key(first) != pair_key(r):
            raise ValueError("different batches across continuations")
        r.update(complete=True, continuation_s=sync()-start)
        save()
        first = r
        print(arm, "finished", r.get("bench", {}).get("all"), flush=True)
    return first, r


def pair_key(r):
    return (r["cfg"], r["data"], r["bpe"], r["seed"], r["schedule"], r["books"], r["chat"],
            [(e["packed"], e["targets"], e["steps"]) for e in r["epochs"]], r.get("bench_hash"))


def run(a):
    cfg = recipe(a.size)
    if a.cpu:
        cfg["train"].update(batch=2, warmup=2)
    ds = common.dataset(cfg["data"]["languages"])
    if ds["version"] != "0.28.0" or len(ds["sha256"]) != 18:
        raise ValueError("wrong release")
    name = tokenizer.for_config(cfg, ds["version"])
    if common.sha256(common.TOKENIZERS/name/"tokenizer.json") != BPE:
        raise ValueError("wrong tokenizer")
    tok = tokenizer.load(name)
    torch.backends.cuda.matmul.allow_tf32 = True
    inputs = read(cfg, tok, a.seed, a.cpu)
    train_pair(cfg, tok, a.seed, a.rate == "early", ds, inputs, a.out, a.cpu)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size", choices="sml")
    p.add_argument("seed", type=int, choices=range(3))
    p.add_argument("rate", choices=("stock", "early"))
    p.add_argument("out", type=Path)
    p.add_argument("--cpu", action="store_true", help="tiny correctness run only")
    run(p.parse_args())
