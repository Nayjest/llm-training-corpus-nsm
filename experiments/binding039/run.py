"""Matched vg9 screen on mixed 512/2048 token rows. Use the frozen 0.39.0 arrays."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch

from experiments.binding039.candidates import ARMS, candidate, identical_core
from training import bench, common, data, tokenizer, train, transfer_bench


def dump(path, values):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=1, allow_nan=False))
    tmp.replace(path)


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


HERE = Path(__file__).parent
RESULTS = HERE / "results"
DEST = common.CHECKPOINTS / "_refine039_sample"
EPOCHS = 1


@torch.no_grad()
def generation_check(net, eos, seed=7):
    net.eval()
    ids = torch.randint(1, net.config.vocab_size, (4, 83), generator=torch.Generator().manual_seed(seed)).to(next(net.parameters()).device)
    mask = torch.ones_like(ids)
    for i, length in enumerate((0, 3, 10, 23)):
        ids[i, :length] = eos
        mask[i, :length] = 0
    pre = net(ids[:, :-3], attention_mask=mask[:, :-3], use_cache=True)
    cache = pre.past_key_values
    errors = []
    matches = 0
    for end in (81, 82, 83):
        out = net(ids[:, end-1:end], attention_mask=mask[:, :end], use_cache=True, past_key_values=cache)
        cache = out.past_key_values
        direct = net(ids[:, :end], attention_mask=mask[:, :end], use_cache=False).logits[:, -1]
        got = out.logits[:, -1]
        errors.append(float((got-direct).norm()/direct.norm()))
        matches += int((got.argmax(-1) == direct.argmax(-1)).sum())
    return dict(relative=errors, top1=matches, tested=12)


@torch.no_grad()
def generation_clock(net):
    # Identical prompt widths and new token counts, excluding tokenization.
    net.eval()
    ids = torch.randint(1, 8192, (32, 96), generator=torch.Generator().manual_seed(7)).cuda()
    elapsed = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(4):
            t = now()
            out = net.generate(ids, attention_mask=torch.ones_like(ids), min_new_tokens=48,
                               max_new_tokens=48, do_sample=False, use_cache=True, pad_token_id=0)
            elapsed.append(now()-t)
            assert out.shape[1] == 144
    return elapsed[1:]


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
    for b in (96, 32):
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
    report['composition'] = transfer_bench.composition(net, tok, out/'steps.jsonl.gz', items, resp, 32)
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
    net = candidate(cfg, meta['vocab'], eos, meta["seed"], arm).train()
    from experiments.binding039.cpu import fingerprint
    baseline = candidate(cfg, meta["vocab"], eos, meta["seed"], "vg9")
    identical_core(net, baseline)
    control_sha = fingerprint(baseline)
    del baseline
    initial = fingerprint(net)
    net.cuda()
    opt = train.optimizer_of(net, t)
    import torch._dynamo as dynamo
    for name_key in ("recompile_limit", "cache_size_limit"):
        if hasattr(dynamo.config, name_key):
            setattr(dynamo.config, name_key, max(getattr(dynamo.config, name_key), 32))
    decoder = train.text_decoder(net, total)
    assert decoder is not net.model
    backend = train.training_geglu(net, 9, "inductor", None)
    ce = train.text_ce_backend(9, meta["vocab"], backend, None)
    assert ce == "torch"
    assert backend == "torch"
    assert train.training_canon(net, 9, "inductor", backend, None) == "torch"
    assert train.training_delta(net, 9, "inductor", backend, None, context=512) == "torch"
    assert torch.are_deterministic_algorithms_enabled()
    info = dict(name=name, arm=arm, initial=initial, control_sha=control_sha, deterministic=True, blocks=[],
                params=train.sizes(net)["total"], backend=backend, text_ce=ce,
                gpu=torch.cuda.get_device_name(), torch=torch.__version__, inputs_sha=meta["inputs_sha"],
                steps=total, epochs=[], prepare_s=meta["prepare_s"])
    dump(out/'input.json', meta)
    print("start", name, info, flush=True)
    step = tokens = 0
    if (out/'trained.json').is_file() and (out/'weights.pt').is_file():
        del opt, decoder
        net.load_state_dict(torch.load(out/'weights.pt', weights_only=True, map_location='cpu'))
        info = json.loads((out/'trained.json').read_bytes())
        return finish(meta, size, arm, root, out, net, tok, eos, info)
    torch.cuda.reset_peak_memory_stats()
    start = now()
    for e, count in enumerate(counts, 1):
        ids, mask, long = torch.load(DEST / f"epoch{e}.pt", map_location='cpu', weights_only=True)
        assert len(long) == len(ids) == bs * count
        assert int(long.sum()) == 4 * meta["long_sequences"]
        ids, mask, long = ids.long().cuda(), mask.cuda(), long.cuda()
        begin = now()
        seen = torch.zeros((), dtype=torch.long, device='cuda')
        for b in range(0, len(ids), bs):
            rate = train.text_lr_at(step, total, t, counts)
            for group in opt.param_groups:
                group['lr'] = rate
            loss, n = train.text_step(net, decoder, ids[b:b+bs], t, eos, mask[b:b+bs], ce_backend=ce,
                                      long_rows=long[b:b+bs], span=4)
            torch.nn.utils.clip_grad_norm_(net.parameters(), t["clip"])
            opt.step()
            opt.zero_grad(set_to_none=True)
            seen.add_(n)
            step += 1
            if step % 250 == 0 or step in (1,10,50,100):
                value = float(loss.detach())
                if step % 250 == 0:
                    info["blocks"].append(dict(step=step, seconds=now()-start, loss=value))
                print(name, step, "/", total, round(value, 4), round(now()-start,1), flush=True)
                if not math.isfinite(value):
                    raise ValueError(f"{name} non-finite loss")
        end = now()
        tokens += int(seen)
        del ids, mask, long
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
    torch.save(net.state_dict(), out/'weights.tmp')
    (out/'weights.tmp').replace(out/'weights.pt')
    dump(out/'trained.json', info)
    finish(meta, size, arm, root, out, net, tok, eos, info)


def finish(meta, size, arm, root, out, net, tok, eos, info):
    torch.backends.cuda.matmul.allow_tf32 = False
    info["cache"] = generation_check(net, eos)
    torch.backends.cuda.matmul.allow_tf32 = True
    info["decode"] = generation_clock(net)
    evaluate(net, tok, eos, out, info)
    dump(out/'done.json', info)
    print('done', info['name'], info['score']['all'], info["cache"], flush=True)


if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = True
    train.deterministic()
    arm, size = sys.argv[1:]
    assert arm in ARMS and size in ("s", "m", "l", "local")
    meta = json.loads((DEST / 'meta.json').read_bytes())
    assert meta["dataset"] == "0.39.0" and meta["seed"] == 0
    assert len(meta["counts"]) == EPOCHS and meta["chat_steps"] > 0
    assert meta["chat_lr"] == .0001 and meta["vocab"] == 8192
    assert meta["tokenizer"]["tokenizer_sha256"] == "e8a21ea92efecd8cd3b7976c16035f71859662d3444d3d44f3880345fab07037"
    assert meta["inputs_sha"] == "9df90c8b3950bfcaf7d5016f5b3a2168591f4d77844f522893ce69d63e00e55a"
    assert common.sha256(common.HERE/"tokenizers"/meta["tokenizer"]["name"]/"tokenizer.json") == meta["tokenizer"]["tokenizer_sha256"]
    actual = hashlib.sha256()
    for filename in ("epoch1.pt", "chat.pt"):
        for tensor in torch.load(DEST / filename, weights_only=True, map_location="cpu"):
            actual.update(tensor.numpy())
    assert actual.hexdigest() == meta["inputs_sha"]
    cases()
    if size == "local":
        from experiments.binding039.cpu import check
        cfg = meta["configs"]["s"]
        tok = tokenizer.load(meta["tokenizer"]["name"])
        assert tok.get_vocab_size() == meta['vocab']
        print(check(candidate(cfg, meta["vocab"], meta["eos"], meta["seed"], arm), arm))
    else:
        execute(meta, RESULTS, size, arm)
