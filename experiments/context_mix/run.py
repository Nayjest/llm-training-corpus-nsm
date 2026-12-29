"""Matched 0.32.0 training, chat and evaluation for the four challengers."""

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch

from contextlib import contextmanager
from unittest.mock import patch

from training import bench, book_bench, book_cases, books, common, data, evaluate, tokenizer, train
from training.model import sizes
from .layers import ARMS, candidate, describe, cache_bytes
from .inputs import BPE, digest, recipe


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


@contextmanager
def observe_chat(record):
    """Fingerprint actual model inputs and shifted training targets, after all insertions."""
    batches = train.chat_batches
    ids_hash = hashlib.sha256()
    labels_hash = hashlib.sha256()

    def capture(*args, **kwargs):
        for ids, labels, fill in batches(*args, **kwargs):
            ids_hash.update(ids.contiguous().numpy())
            labels_hash.update(labels.contiguous().numpy())
            yield ids, labels, fill

    with patch.object(train, "chat_batches", capture):
        yield
    record.update(ids=ids_hash.hexdigest(), targets=labels_hash.hexdigest())


def train_arm(cfg, tok, seed, arm, ds, inputs, out, cpu, limit):
    t, d, ctx = cfg["train"], cfg["data"], cfg["model"]["context"]
    rows, (checks, cats), schedule, book_meta = inputs
    if not cpu and schedule.meta.get("full_passes", 0) < 1:
        raise ValueError("the book pass is incomplete")
    eos = data.eos_id(tok)
    device = torch.device("cpu" if cpu else "cuda")
    if limit and limit > sum(math.ceil(x/t["batch"]) for x in schedule.rows):
        raise ValueError("step cap exceeds scheduled rows")
    counts = train.step_counts(schedule.count, t["batch"], t["epochs"], limit)
    total = sum(counts)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "metrics.json"
    if path.exists() and common.read_json(path)["complete"]:
        raise FileExistsError(path)
    net, baseline = candidate(cfg, tok.get_vocab_size(), eos, seed, arm)
    net = net.to(device).train()
    opt = train.optimizer_of(net, t)
    decoder = train.text_decoder(net, total)
    if not cpu and decoder is net.model:
        raise ValueError("expected compiled text model")
    m = cfg["model"]
    w, n = m["hidden_size"], m["layers"]
    ceiling = w*(tok.get_vocab_size()+1) + n*(4*w*w + 3*w*m["ffn"] + 2*w + 2*m["head_dim"])
    if not sizes(net)["total"] <= baseline <= ceiling:
        raise ValueError("parameter ceiling")
    r = dict(arm=arm, seed=seed, data=ds, bpe=BPE, cfg=cfg, parameters=sizes(net), ceiling=ceiling,
             geometry=describe(net, arm), baseline=baseline,
             books=book_meta, schedule=schedule.meta, steps=total, epochs=[], cpu=cpu, complete=False,
             compiled=decoder is not net.model, environment=common.environment(), source=common.git()["commit"])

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

    if not cpu:
        torch.cuda.reset_peak_memory_stats()
    step, start = 0, sync()
    print(arm, total, "steps", flush=True)
    for e, count in enumerate(counts):
        ids, _ = schedule.packed(rows, ctx, eos, seed, e, tok, d["layouts"])
        if cpu and schedule.places[e]:
            # Exercise the book path even in the tiny CPU check.
            ids = ids.clone()
            ids[0] = ids[schedule.places[e][0]].clone()
        ids = ids[:count*t["batch"]]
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
                for group in opt.param_groups:
                    group["lr"] = train.text_lr_at(step, total, t, counts)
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
            summary["windows"].append(dict(step=step, loss=mean_loss, tokens=num, seconds=sync()-tic))
            print(arm, step, "/", total, "loss", round(mean_loss, 5), flush=True)
            save()
        if sum(x["tokens"] for x in summary["windows"]) != summary["targets"]:
            raise ValueError("incorrect target count")
        del batches
        if not cpu:
            summary["peak_allocated"] = torch.cuda.max_memory_allocated()
        summary.update(validate())
        save()
    chat = r["chat"] = {}
    rate = cfg["chat"].get("lr", t["lr"]*.1)
    target = 2 if cpu else max(1, round(total*cfg["chat"]["share"]))
    stats = {}
    log = out / "chat.jsonl"
    log.write_text("", encoding="utf-8")
    with observe_chat(chat):
        steps, tokens = train.chat_phase(net, opt, rows, tok, eos, ctx, seed+7919, target, t,
                                         lambda _: rate, log, total, len(counts), 0,
                                         instruction_rate=cfg["chat"]["instruction_rate"],
                                         languages=d["languages"], instruction_stats=stats,
                                         instruction_rows=common.INSTRUCTION_ROWS)
    chat.update(steps=steps, tokens=tokens, lr=rate, instructions=stats)
    r["final"] = validate()
    net.eval()
    if cpu:
        with torch.no_grad():
            prefix = torch.tensor([[eos, 7, 9, 3]], device=device)
            cache = net(prefix[:, :-1], use_cache=True).past_key_values
            last = net(prefix[:, -1:], use_cache=True, past_key_values=cache).logits
            full = net(prefix, use_cache=False).logits
            torch.testing.assert_close(last, full[:, -1:], atol=1e-4, rtol=1e-4)
            r["cache_max_error"] = float((last-full[:, -1:]).abs().max())
    else:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            prefix = torch.arange(ctx, device=device)[None, :]
            cache = net(prefix, use_cache=True, logits_to_keep=1).past_key_values
            r["kv_bytes"] = cache_bytes(cache)
            expected = 4 * ctx * w * n // (2 if arm in ("gqa", "shared") else 1)
            if r["kv_bytes"] != expected:
                raise ValueError("unexpected BF16 KV allocation")
            del cache
        items = bench.items()
        r["bench_hash"] = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
        prompts = [data.chat_prompt(bench.chat_messages(i)) for i in items]
        answers, ended = bench.generate_chat(net, tok, eos, tok.token_to_id(common.END), prompts, batch=32)
        r["bench"] = dict(bench.totals(bench.score(items, answers, ended)), ended=sum(ended))
        common.write_json(out/"answers.json", dict(answers=answers, ended=ended))
        # A separate diagnostic, never part of the 977-item selection metric.
        _, cases = book_cases.load()
        replies = book_bench.generate(net, tok, cases, ctx, 32, "chat")
        r["book_cognition_v2"] = book_bench.totals(replies)
        common.write_json(out/"book_replies.json", [
            [row[k] for k in ("lang", "case_id", "gold", "reply", "ended")] for row in replies
        ])
    r.update(complete=True, wall_s=sync()-start)
    save()
    print(arm, "finished", round(r["wall_s"], 1), flush=True)
    return r


def pair_key(r):
    return (r["cfg"], r["data"], r["bpe"], r["seed"], r["schedule"], r["books"], r["chat"],
            [(e["packed"], e["targets"], e["steps"]) for e in r["epochs"]], r.get("bench_hash"))


def run(a):
    cfg = recipe(a.size)
    limit = a.steps
    if a.cpu:
        cfg["train"].update(batch=2, epochs=1, warmup=2)
        cfg["books"]["min_passes"] = 0
        limit = limit or 4
    else:
        cfg["train"]["epochs"] = a.epochs
    if not a.cpu and limit is not None:
        raise ValueError("cloud comparisons require the full epoch")
    if limit is not None and limit < 1:
        raise ValueError("positive step count required")
    ds = common.dataset(cfg["data"]["languages"])
    if ds["version"] != "0.32.0" or len(ds["sha256"]) != 18:
        raise ValueError("wrong release")
    name = tokenizer.for_config(cfg, ds["version"])
    if common.sha256(common.TOKENIZERS/name/"tokenizer.json") != BPE:
        raise ValueError("wrong tokenizer")
    tok = tokenizer.load(name)
    torch.backends.cuda.matmul.allow_tf32 = True
    inputs = read(cfg, tok, a.seed, a.cpu)
    shift = (a.seed + 2 * "sml".index(a.size)) % len(ARMS)
    arms = [a.arm] if a.arm else ARMS[shift:] + ARMS[:shift]
    matched = None
    for arm in arms:
        folder = a.out / arm
        path = folder / "metrics.json"
        if path.exists() and common.read_json(path)["complete"]:
            r = common.read_json(path)
            if (r["cfg"] != cfg or r["seed"] != a.seed or r["arm"] != arm or r["data"] != ds
                    or r["cpu"] != a.cpu or (limit and r["steps"] != limit)):
                raise ValueError("different run at output path")
        else:
            r = train_arm(cfg, tok, a.seed, arm, ds, inputs, folder, a.cpu, limit)
        key = json.dumps(pair_key(r), sort_keys=True)
        if matched is not None and matched != key:
            raise ValueError("input mismatch")
        matched = key
        gc.collect()
        if not a.cpu:
            torch.compiler.reset()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size", choices="sml")
    p.add_argument("seed", type=int, choices=range(3))
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int)
    p.add_argument("--epochs", type=int, choices=(1,), default=1)
    p.add_argument("--cpu", action="store_true", help="tiny correctness run only")
    p.add_argument("--arm", choices=ARMS)
    run(p.parse_args())
