"""One-card vg4 training timings, with AdamW LR zero. All inputs are synthetic."""
import gc
from pathlib import Path
from statistics import median
import subprocess
import tomllib
import traceback

import torch
import torch.nn.functional as F

from experiments.vg4lab import delta, run
from experiments.vg4next import combo, fast_chunks
from training import train

OUT = Path(__file__).parent / "speed" / "gpu.json"
REFERENCE = delta._chunks


def ce_check(fuse):
    from experiments.vg4next.compact_ce import loss
    checks = []
    for n, std, upstream in ((1, 25., .3), (19, 3., 1.), (1013, 5., .21), (15817, 7., 1.), (16352, 1., 1.)):
        x = torch.empty((n, 8192), device="cuda", dtype=torch.bfloat16).normal_(std=std).requires_grad_()
        labels = x.detach().argmax(-1)
        labels[1::2] = torch.randint(0, 8192, labels[1::2].shape, device=x.device)
        ref = F.cross_entropy(x.float(), labels)
        grad, = torch.autograd.grad(ref * upstream, (x,))
        got = loss(x, labels, fuse)
        other, = torch.autograd.grad(got * upstream, (x,))
        assert torch.equal(got, ref)
        checks.append(dict(n=n, changed=int((grad != other).sum()), max_abs=float((grad - other).abs().max()),
                           rel=float((grad.float() - other.float()).norm() / grad.float().norm())))
    return checks


def compact(net, decoder, batch, batch_size, eos, mask, fuse):
    from experiments.vg4next.compact_ce import loss
    labels = batch.masked_fill(batch < 0, -100)
    labels[:len(mask)].masked_fill_(~mask, -100)
    ids = batch.masked_fill(batch < 0, eos)
    with train.autocast(batch.device):
        hidden = decoder(input_ids=ids, use_cache=False).last_hidden_state
        targets = labels[:, 1:]
        keep = targets != -100
        logits = net.lm_head(hidden[:, :-1][keep])
        return loss(logits, targets[keep], fuse), keep.sum()


def gradients(net, decoder, batch, mask, fuse):
    inputs = (net, decoder, batch, len(batch), 0, mask)
    net.zero_grad(set_to_none=True)
    loss, _ = train.text_loss(*inputs) if fuse is None else compact(*inputs, fuse)
    loss.backward()
    return float(loss.detach()), torch.cat([p.grad.detach().flatten() for p in net.parameters()])


def compare(obs, ref):
    v, g = obs
    val, grad = ref
    return dict(loss_diff=v-val, changed=int((g != grad).sum()), max_abs=float((g-grad).abs().max()),
                rel=float((g-grad).norm()/grad.norm()))


def measure(cfg, mode, batch, mask, fuse, reference):
    delta._chunks = getattr(fast_chunks, mode) if mode in ("parallel","grouped","wide") else REFERENCE
    if mode == "combo":
        net = combo.candidate(cfg, 8192, 0, 0, mode)
    else:
        net = run.candidate(cfg, 8192, 0, 0, "base" if mode == "base" else "delta")
    net = net.cuda().train()
    t = cfg['train']
    opt = train.optimizer_of(net, dict(t, lr=0.))
    decoder = train.text_decoder(net, 35429)
    assert decoder is not net.model
    assert train.training_geglu(net, "3.1", "inductor", None) == "triton"
    args = net, decoder, batch, len(batch), 0, mask

    def loop(n, use):
        start = run.now()
        for _ in range(n):
            loss, count = train.text_loss(*args) if use is None else compact(*args, use)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), t["clip"])
            opt.step()
            opt.zero_grad(set_to_none=True)
        elapsed = run.now()-start
        assert torch.isfinite(loss) and int(count) == 32 * 511
        return elapsed

    masked = mask.clone()
    masked[::3, :132] = False
    original = gradients(net, decoder, batch, masked, None)
    if mode == "delta" and reference is None:
        reference = original
    stats = dict(mode=mode)
    if mode not in ("base","combo"):
        stats["vs_delta"] = compare(original, reference)
    if fuse is not None and mode != "base":
        other = gradients(net, decoder, batch, masked, fuse)
        stats["head_check"] = compare(other, original)
        del other
    net.zero_grad(set_to_none=True)
    del original
    options = [None] if fuse is None or mode == 'base' else [None, fuse]
    times = {key: [] for key in options}
    for key in options:
        loop(16, key)
    # Interleave to average out temperature and clock changes.
    for i in range(3):
        for key in (options if i%2 == 0 else options[::-1]):
            torch.cuda.reset_peak_memory_stats()
            times[key].append(loop(24, key))
            label = 'native' if key is None else 'compact'
            stats[label] = dict(seconds=times[key], steps=24, tokens_s=24*32*511/median(times[key]),
                                peak_bytes=torch.cuda.max_memory_allocated())
    stats["telemetry"] = subprocess.check_output(["nvidia-smi",
        "--query-gpu=power.limit,clocks.sm,temperature.gpu","--format=csv,noheader"], text=True).strip()
    return stats, reference


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0)
    OUT.parent.mkdir(exist_ok=True, parents=True)
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, sizes={}, ce={})
    fuse = None
    for use in (True, False):
        try:
            checks = ce_check(use)
            result['ce'][str(use)] = checks
            print("CE", use, checks, flush=True)
            if not any(r['changed'] for r in checks):
                fuse = use
                break
        except Exception:
            result["ce"][str(use)] = traceback.format_exc()[-1200:]
            traceback.print_exc()
    if fuse is None and isinstance(result['ce'].get('True'), list):
        # Record latency for diagnosis even if this build is not bit-exact.
        fuse = True
    result["selected_fusion"] = fuse
    run.dump(OUT,result)
    batch = torch.randint(1, 8192, (32,512), generator=torch.Generator().manual_seed(7)).cuda()
    mask = torch.ones_like(batch, dtype=torch.bool)
    for size in "sml":
        cfg = tomllib.loads(Path(f'training/configs/{size}-c-e10.toml').read_text())
        result["sizes"][size] = []
        reference = None
        for mode in ("delta", "parallel", "grouped", "wide", "base", "combo", "delta"):
            gc.collect()
            torch.cuda.empty_cache()
            torch.compiler.reset()
            print("timing", size, mode, flush=True)
            try:
                row, reference = measure(cfg,mode,batch,mask,fuse,reference)
                result["sizes"][size].append(row)
                print(size,mode,round(row["native"]["tokens_s"]),round(row.get("compact",{}).get("tokens_s",0)),flush=True)
            except Exception:
                traceback.print_exc()
                result["sizes"][size].append(dict(mode=mode,error=traceback.format_exc()[-1200:]))
            run.dump(OUT,result)


if __name__ == "__main__":
    main()
