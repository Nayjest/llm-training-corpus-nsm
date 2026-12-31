"""Evaluate the ten-epoch candidates and controlled chat tails on identical data."""
import copy
import gc
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch

from experiments.final035 import chatbench, scoring, shapes
from experiments.final035.prepare import DEST
from training import train, tokenizer, transfer_bench


def dump(path, values):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2, allow_nan=False))
    tmp.replace(path)


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


class Average:
    def __init__(self, net, steps):
        self.params = list(net.parameters())
        self.start = steps // 2
        self.n = 0

    @torch.no_grad()
    def __call__(self, *_):
        self.n += 1
        if self.n == self.start:
            self.means = [p.detach().clone() for p in self.params]
        elif self.n > self.start:
            torch._foreach_lerp_(self.means, self.params, .01)


def lr_tail(i, target, rate):
    return rate * (.55 + .45 * math.cos(math.pi * i / max(1, target-1)))


def execute(data, root, size, arm):
    name = size + '-' + arm
    out = root / name
    out.mkdir(exist_ok=True, parents=True)
    if (out / 'done.json').exists():
        return
    cfg, eos = data["configs"][size], data["eos"]
    t, bs = cfg["train"], cfg["train"]["batch"]
    counts = data["counts"]
    total, target = sum(counts), data["chat_steps"]
    train.prepare_text_schedule(t, cfg['model']['arch'], len(counts), None)
    tok = tokenizer.load(data["tokenizer"]["name"])
    net = shapes.candidate(cfg, data['vocab'], eos, data["seed"], arm).to("cuda").train()
    opt = train.optimizer_of(net, t)
    decoder = train.text_decoder(net, total)
    assert decoder is not net.model
    backend = train.training_geglu(net, "2.1", "inductor", None)
    assert backend == ("triton" if arm != "relu2" else None)
    info = dict(name=name, shape=shapes.describe(net), params=train.sizes(net)["total"],
                backend=backend, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                inputs_sha=data["inputs_sha"], steps=total, epochs=[], prepare_s=data["prepare_s"])
    dump(out/'input.json', data)
    print("start", name, info, flush=True)
    step = tokens = 0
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
            if step % 500 == 0:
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
    # Copy the optimizer state as well as weights before branching.
    ids, targets = [a.long() for a in torch.load(DEST/'chat.pt', map_location='cpu', weights_only=True)]
    lr = data["chat_lr"]
    def batches(*_, **kwargs):
        for i in range(0, len(ids), bs):
            yield ids[i:i+bs], targets[i:i+bs], 0.
    if arm == "base":
        state = copy.deepcopy((net.state_dict(), opt.state_dict()))
        info["timing"] = chatbench.measure(net, decoder, ids, targets, t, lr, eos)
        dump(out/'timing.json', info)
        print(name, 'paired', info['timing']['comparisons'], flush=True)
    def grade(label):
        begin = now()
        result = scoring.score(net, tok, eos, out/label)
        print(name, label, result["passed"], '/', result["total"], flush=True)
        dump(out/label/'summary.json', dict(score=result, seconds=now()-begin))
        items = list(transfer_bench.cases())
        resp = transfer_bench.predict(net, tok, (r["prompt"] for r in items), 64)
        report = transfer_bench.report([dict(**r, **resp[r["prompt"]]) for r in items])
        dump(out/label/'transfer.json', report)
        print(name, label, 'transfer', report['rank']['all']['source']['accuracy'], flush=True)
        return result["passed"]
    info["scores"] = {}
    info["chat"] = {}
    for branch in (["stock", "lr", "compiled"] if arm == "base" else ["stock"]):
        if branch != 'stock':
            net.load_state_dict(state[0])
            opt.load_state_dict(copy.deepcopy(state[1]))
        avg = Average(net, target)
        hook = opt.register_step_post_hook(avg) if branch == 'stock' else None
        begin = now()
        with patch.object(train, "chat_batches", batches):
            steps, n = train.chat_phase(net, opt, [], tok, eos, 512, 7919, target, t,
                (lambda i: lr_tail(i,target,lr)) if branch == "lr" else lambda i: lr,
                out/f'{branch}.jsonl', total, len(counts), tokens,
                decoder=decoder if branch=='compiled' else None)
        assert steps == target
        info['chat'][branch] = dict(steps=steps, tokens=n-tokens, seconds=now()-begin)
        if hook:
            hook.remove()
        info['scores'][branch] = grade(branch)
        if hook:
            assert avg.n == steps
            with torch.no_grad():
                torch._foreach_copy_(avg.params, avg.means)
            info['scores']['ema'] = grade('ema')
        dump(out/'timing.json', info)
    dump(out/'done.json', info)
    print('done', name, info['scores'], flush=True)


if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = True
    args = sys.argv[1:]
    meta = json.loads((DEST / 'meta.json').read_text())
    assert meta["dataset"] == "0.35.0" and len(meta['counts']) == 10
    scoring._cases()
    for job in args[1:]:
        execute(meta, Path('experiments/final035/results') / args[0], *job.split(':'))
        gc.collect()
        torch.cuda.empty_cache()
        torch.compiler.reset()
