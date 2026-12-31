"""Ten-epoch vg3.1 experiment. Run on the pack saved by prepare.py."""
import gc
import gzip
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch

from experiments.vg4lab.prepare import DEST
from training import bench, common, data, tokenizer, train, transfer_bench


def dump(path, values):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=1, allow_nan=False))
    tmp.replace(path)


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def candidate(cfg, vocab, eos, seed, arm):
    assert arm in ("base", "ffn", "canon", "attnres", "delta")
    net = train.build(cfg, vocab, eos, seed)
    n = train.sizes(net)["total"]
    if arm != "base":
        net = importlib.import_module("experiments.vg4lab." + arm).adapt(net)
    final = train.sizes(net)["total"]
    assert .999 * n <= final <= n, (n, final)
    return net


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def cases():
    rows = bench.items()
    release = common.read_json(common.REPO / "bench" / "versions.json")["7.0.0"]
    assert len(rows) == 2818 and bench.runner().VERSION == "7.0.0"
    assert digest(rows) == release["items_sha256"]
    return rows, [data.chat_prompt(bench.chat_messages(i)) for i in rows]


def verify(folder):
    with gzip.open(folder / "answers.json.gz", "rt", encoding="utf-8") as f:
        packet = json.load(f)
    items, prompts = cases()
    assert packet["prompts_sha256"] == digest(prompts)
    assert len(packet["answers"]) == len(packet["ended"]) == len(items)
    rows = bench.score(items, packet["answers"], packet["ended"])
    return dict(**bench.totals(rows), ended=sum(packet["ended"]))


def evaluate(net, tok, eos, out, info):
    _, prompts = cases()
    net.eval()
    begin = now()
    for b in (96,32):
        try:
            answers, ended = bench.generate_chat(net, tok, eos, tok.token_to_id(common.END), prompts, batch=b)
            break
        except torch.cuda.OutOfMemoryError:
            if b == 32:
                raise
            torch.cuda.empty_cache()
    with gzip.open(out / "answers.json.gz", "wt", encoding="utf-8") as f:
        json.dump(dict(answers=answers, ended=ended, prompts_sha256=digest(prompts)), f, ensure_ascii=False)
    score = verify(out)
    info.update(score=score, generation_batch=b, score_s=now()-begin)
    dump(out/'score.json', info)
    print(info["name"], "chat", score['all'], flush=True)
    items = list(transfer_bench.cases())
    resp = transfer_bench.predict(net, tok, (r["prompt"] for r in items), 32)
    report = transfer_bench.report([dict(**r, **resp[r["prompt"]]) for r in items])
    dump(out/'transfer.json', report)
    print(info["name"], 'transfer', report['rank']['all']['source']['accuracy'], flush=True)


def execute(meta, root, size, arm):
    name = size + '-' + arm
    out = root / name
    out.mkdir(exist_ok=True, parents=True)
    if (out/'done.json').exists():
        return
    cfg, eos = meta["configs"][size], meta["eos"]
    t, bs = cfg["train"], cfg["train"]["batch"]
    counts = meta["counts"]
    total, target = sum(counts), meta["chat_steps"]
    train.prepare_text_schedule(t, cfg['model']['arch'], len(counts), None)
    tok = tokenizer.load(meta["tokenizer"]["name"])
    net = candidate(cfg, meta['vocab'], eos, meta["seed"], arm).to("cuda").train()
    opt = train.optimizer_of(net, t)
    decoder = train.text_decoder(net, total)
    assert decoder is not net.model
    backend = train.training_geglu(net, "3.1", "inductor", None)
    assert backend == "triton"
    info = dict(name=name, params=train.sizes(net)["total"], backend=backend,
                gpu=torch.cuda.get_device_name(), torch=torch.__version__, inputs_sha=meta["inputs_sha"],
                steps=total, epochs=[], prepare_s=meta["prepare_s"])
    dump(out/'input.json', meta)
    print("start", name, info, flush=True)
    step = tokens = 0
    torch.cuda.reset_peak_memory_stats()
    start = now()
    for e, count in enumerate(counts, 1):
        ids, mask = torch.load(DEST / f"epoch{e}.pt", map_location='cpu', weights_only=True)
        ids, mask = ids.long().to('cuda'), mask.to('cuda')
        begin = now()
        seen = torch.zeros((), dtype=torch.long, device='cuda')
        for b in range(0, len(ids), bs):
            rate = train.text_lr_at(step, total, t, counts)
            for group in opt.param_groups:
                group['lr'] = rate
            loss, n = train.text_loss(net, decoder, ids[b:b+bs], bs, eos, mask[b:b+bs])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), t["clip"])
            opt.step()
            opt.zero_grad(set_to_none=True)
            seen.add_(n)
            step += 1
            if step % 500 == 0 or step in (1,100):
                value = float(loss.detach())
                print(name, step, "/", total, round(value, 4), round(now()-start,1), flush=True)
                if not math.isfinite(value):
                    raise ValueError(f"{name} non-finite loss")
        end = now()
        tokens += int(seen)
        del ids, mask
        assert step == sum(counts[:e])
        info["epochs"].append(dict(steps=count, seconds=end-begin, tokens=int(seen), last=float(loss.detach())))
        dump(out/'timing.json', info)
    info.update(text_s=now()-start, text_tokens=tokens)
    print(name, "text finished", info['text_s'], tokens, flush=True)
    ids, targets = [a.long() for a in torch.load(DEST/'chat.pt', map_location='cpu', weights_only=True)]
    def batches(*_, **kwargs):
        for i in range(0, len(ids), bs):
            yield ids[i:i+bs], targets[i:i+bs], 0.
    begin = now()
    with patch.object(train, "chat_batches", batches):
        steps, n = train.chat_phase(net, opt, [], tok, eos, 512, 7919, target, t,
                                    lambda i: meta['chat_lr'], out/'chat.jsonl', total, len(counts),
                                    tokens, ema=True)
    assert steps == target
    info['chat'] = dict(steps=steps, tokens=n-tokens, seconds=now()-begin)
    info['peak_gib'] = torch.cuda.max_memory_allocated() / 2**30
    dump(out/'timing.json', info)
    del opt, decoder
    net.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    evaluate(net, tok, eos, out, info)
    dump(out/'done.json', info)
    print('done', name, info['score']['all'], flush=True)


if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = True
    args = sys.argv[1:]
    meta = json.loads((DEST / 'meta.json').read_text())
    assert meta["dataset"] == "0.36.0" and len(meta['counts']) == 10
    assert meta["tokenizer"]["tokenizer_sha256"] == "3a62ac3920c8a58e1e55c893db23d3600af03122fb40ea0e8528c96917c7bebc"
    cases()
    for job in args[1:]:
        execute(meta, Path('experiments/vg4lab/results') / args[0], *job.split(':'))
        gc.collect()
        torch.cuda.empty_cache()
        torch.compiler.reset()
