"""Paired dense-chat microbenchmark on a warm text decoder, before real chat training."""

import math
from statistics import median
from time import perf_counter

import torch
import torch.nn.functional as F

from training import train


# Each order and its reverse see the same data within a pair. Each arm
# runs before its comparator three times and after it three times.
_ORDERS = (("base", "defer", "compiled", "both"),
           ("defer", "both", "base", "compiled"),
           ("both", "base", "compiled", "defer"))
_STEPS = 10
_WARMUP = 2


def _compare(rounds, ref, arm, overhead):
    paired = [100 * (r[ref] / r[arm] - 1) for r in rounds]
    earlier = [list(r).index(arm) < list(r).index(ref) for r in rounds]
    saved = median((r[ref] - r[arm]) / _STEPS for r in rounds)
    return dict(median_pct=median(paired), wins=sum(x > 0 for x in paired),
                earlier_pct=median(x for x, early in zip(paired, earlier) if early),
                later_pct=median(x for x, early in zip(paired, earlier) if not early),
                saved_s_per_step=saved, break_even_steps=math.ceil(overhead / saved) if saved > 0 else None)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _backward(model, decoder, ids, targets, device):
    ids = ids.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)
    with train.autocast(device):
        hidden = decoder(input_ids=ids, use_cache=False).last_hidden_state
        keep = targets != -100
        logits = model.lm_head(hidden[:, :-1][keep]).float()
        loss = F.cross_entropy(logits, targets[keep])
    loss.backward()
    return loss.detach(), keep


def _probe(model, decoder, batch, device):
    # Same parameters, same batch, no optimizer updates. Charge any extra
    # startup cost over the second call to the reuse arm for break-even.
    first, warm, losses = {}, {}, {}
    for key, forward in (("base", model.model), ("compiled", decoder)):
        for times in (first, warm):
            model.zero_grad(set_to_none=True)
            _sync(device)
            start = perf_counter()
            loss, _ = _backward(model, forward, *batch, device)
            _sync(device)
            times[key] = perf_counter() - start
        losses[key] = float(loss)
        grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad])
        if key == "base":
            ref = grads
    delta = grads - ref
    numeric = dict(losses=losses, loss_abs=abs(losses["base"] - losses["compiled"]),
                   grad_rel_l2=float(delta.norm() / ref.norm().clamp_min(1e-12)),
                   grad_max_abs=float(delta.abs().max()))
    return numeric, first, warm


def _block(model, decoder, batches, device, opt, t, lr, defer):
    # Time both host transfers, forward, backward, clipping, AdamW and
    # the final host read. Packed data preparation and JSONL I/O are excluded.
    tokens = torch.zeros((), dtype=torch.long, device=device) if defer else 0
    _sync(device)
    start = perf_counter()
    for ids, targets in batches:
        for group in opt.param_groups:
            group["lr"] = lr
        loss, keep = _backward(model, decoder, ids, targets, device)
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        tokens += keep.sum() if defer else int(keep.sum())
    tokens, loss = int(tokens), float(loss)
    _sync(device)
    return perf_counter() - start, tokens, loss


def measure(model, decoder, ids, targets, t, lr, eos):
    """Compare two changes independently and together. Inputs are already EOS-filled."""
    if ids.ndim != 2 or targets.shape != ids[:, 1:].shape:
        raise ValueError("expected chat IDs and shifted, answer-masked targets")
    batch = t["batch"]
    steps = len(ids) // batch
    span = _WARMUP + _STEPS
    if steps < span:
        raise ValueError(f"need at least {span} full batches")
    device = train.device_of(model)
    _sync(device)
    start = perf_counter()
    state = [(p, p.detach().clone()) for p in (*model.parameters(), *model.buffers())]
    grads = [(p, p.grad) for p in model.parameters()]
    modes = [(m, m.training) for m in model.modules()]

    @torch.no_grad()
    def reset():
        model.zero_grad(set_to_none=True)
        for p, original in state:
            p.copy_(original)

    rounds, ends, counts = [], [], []
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        try:
            model.train()
            numeric, first, warm = _probe(model, decoder, (ids[:batch], targets[:batch]), device)
            for i, order in enumerate(_ORDERS):
                offset = (steps - span) * i // max(1, len(_ORDERS) - 1)
                batches = [(ids[j:j+batch], targets[j:j+batch])
                           for j in range(offset * batch, (offset + span) * batch, batch)]
                for arms in (order, order[::-1]):
                    times, losses, totals = {}, {}, {}
                    for arm in arms:
                        reset()
                        opt = train.optimizer_of(model, t)
                        forward = decoder if arm in ("compiled", "both") else model.model
                        defer = arm in ("defer", "both")
                        _block(model, forward, batches[:_WARMUP], device, opt, t, lr, defer)
                        times[arm], totals[arm], losses[arm] = _block(
                            model, forward, batches[_WARMUP:], device, opt, t, lr, defer)
                        del opt
                    if len(set(totals.values())) != 1:
                        raise ValueError(f"target count mismatch: {totals}")
                    rounds.append(times)
                    counts.append(totals["base"])
                    ends.append(losses)
                if (perf_counter() - start) * (i + 2) / (i + 1) > 90:
                    break
        finally:
            reset()
            for p, grad in grads:
                p.grad = grad
            for m, mode in modes:
                m.training = mode
            _sync(device)

    overhead = max(0., first["compiled"] - warm["compiled"])
    comparisons = dict(compile=_compare(rounds, "base", "compiled", overhead),
                       defer=_compare(rounds, "base", "defer", 0.),
                       both=_compare(rounds, "base", "both", overhead),
                       defer_after_compile=_compare(rounds, "compiled", "both", 0.))
    numeric["defer_max_end_loss_abs"] = max(abs(r[a] - r[b]) for r in ends
                                              for a, b in (("base", "defer"), ("compiled", "both")))
    return dict(rounds=rounds, comparisons=comparisons, numeric=numeric, first_s=first, warm_s=warm,
                estimated_startup_s=overhead, elapsed_s=perf_counter() - start,
                steps_per_round=_STEPS, warmup_steps=_WARMUP, full_steps=steps,
                reused_decoder=decoder is not model.model, tokens=counts, end_losses=ends)
