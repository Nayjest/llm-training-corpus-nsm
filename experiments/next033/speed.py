"""Paired FFN timing for a single BF16 GPU. Run in a separate process after training."""
import argparse
import json
from pathlib import Path
import statistics
import time
import tomllib

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def swiglu(x):
    g, u = x.chunk(2, dim=-1)
    return F.silu(g) * u


def geglu(x):
    g, u = x.chunk(2, dim=-1)
    return F.gelu(g) * u


def tanh_glu(x):
    g, u = x.chunk(2, dim=-1)
    return F.gelu(g, approximate="tanh") * u


if triton is not None:
    @triton.jit
    def _gate(x, y, dy, dx, width: tl.constexpr, backward: tl.constexpr, block: tl.constexpr):
        col = tl.program_id(0) * block + tl.arange(0, block)
        row = tl.program_id(1)
        ix = row * (2 * width) + col
        iy = row * width + col
        mask = col < width
        g = tl.load(x + ix, mask, 0.).to(tl.float32)
        u = tl.load(x + ix + width, mask, 0.).to(tl.float32)
        cdf = 0.5 * (1.0 + tl.erf(g * 0.7071067811865476))
        if backward:
            grad = tl.load(dy + iy, mask, 0.).to(tl.float32)
            pdf = tl.exp(-0.5 * g * g) * 0.3989422804014327
            tl.store(dx + ix, grad * u * (cdf + g * pdf), mask)
            tl.store(dx + ix + width, grad * g * cdf, mask)
        else:
            tl.store(y + iy, g * cdf * u, mask)


class Fused(torch.autograd.Function):
    """Combine the exact GELU equation and product. Recompute the CDF in backward."""

    @staticmethod
    def forward(ctx, x):
        if not x.is_contiguous() or x.shape[-1] % 2:
            raise ValueError("expected contiguous packed gates")
        width = x.shape[-1] // 2
        y = x.new_empty((*x.shape[:-1], width))
        ctx.grid = (triton.cdiv(width, 256), y.numel() // width)
        _gate[ctx.grid](x, y, None, None, width, False, 256)
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, = ctx.saved_tensors
        dx = torch.empty_like(x)
        _gate[ctx.grid](x, None, dy.contiguous(), dx, x.shape[-1] // 2, True, 256)
        return dx


REFERENCE = {"vg1": swiglu, "vg2": geglu, "tanh": tanh_glu, "fused": geglu, "eager": geglu}


def kernels():
    # Keep both GEMMs and the surrounding autograd graph identical across arms.
    compiled = {name: torch.compile(REFERENCE[name], backend="inductor", fullgraph=True, dynamic=False)
                for name in ("vg1", "vg2", "tanh")}
    return dict(compiled, fused=Fused.apply, eager=geglu)


def schedule(names):
    """Every arm occupies every slot twice. Reverse each rotation to balance ordering."""
    names = list(names)
    for i in range(len(names)):
        ordered = names[i:] + names[:i]
        yield ordered
        yield ordered[::-1]


def shape(size):
    path = Path(__file__).resolve().parents[2] / "training/configs" / f"qwen3-{size}-c-e10.toml"
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    model = cfg["model"]
    return cfg["train"]["batch"], model["context"], model["hidden_size"], model["ffn"]


def tensors(dims, device):
    batch, length, hidden, width = dims
    rng = torch.Generator(device=device).manual_seed(0)

    def rand(*dims, scale=1.):
        return (torch.randn(*dims, generator=rng, device=device) * scale).requires_grad_()

    x = rand(batch, length, hidden)
    gate_up = rand(2 * width, hidden, scale=.02)
    down = rand(hidden, width, scale=.02)
    dy = rand(batch, length, hidden).detach()
    return x, gate_up, down, dy


def step(op, inputs):
    """One FFN with the trainer's FP32 parameters and BF16 autocast on CUDA."""
    x, gate_up, down, dy = inputs
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
        y = F.linear(op(F.linear(x, gate_up)), down)
    return y, *torch.autograd.grad(y, (x, gate_up, down), dy.to(y.dtype))


def compare(actual, reference):
    result = {}
    for name, a, r in zip(("output", "input_grad", "gate_up_grad", "down_grad"),
                          actual, reference, strict=True):
        expected = r.detach().float()
        rel = torch.linalg.vector_norm(a.detach().float() - expected) / expected.norm().clamp_min(1e-12)
        if not torch.isfinite(rel) or rel > .02:
            raise ValueError(f"{name} relative L2 error {float(rel):.5g} exceeds 2%")
        result[name] = float(rel)
    return result


def summarize(rounds):
    base = [r["vg2"] for r in rounds]
    return {name: {"median_ms": statistics.median(r[name] for r in rounds),
                   "paired_time_change_pct": 100 * statistics.median(
                       r[name] / b - 1 for r, b in zip(rounds, base, strict=True))}
            for name in rounds[0]}


def bench(ops, size, steps):
    dims = shape(size)
    data = tensors(dims, "cuda")
    diffs = {}
    for name, op in ops.items():
        diffs[name] = compare(step(op, data), step(REFERENCE[name], data))
        for _ in range(5):
            step(op, data)
    torch.cuda.synchronize()
    rounds = []
    for order in schedule(ops):
        row = {}
        for name in order:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(steps):
                step(ops[name], data)
            end.record()
            end.synchronize()
            row[name] = begin.elapsed_time(end) / steps
        rounds.append(row)
    return dict(shape=dims, relative_l2_vs_eager=diffs, rounds_ms=rounds, summary=summarize(rounds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if triton is None or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("requires Triton and BF16 CUDA")
    begin = time.monotonic()
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                  cuda=torch.version.cuda, unit="one FFN forward + backward, milliseconds",
                  compile_scope="packed gate and product only", steps=args.steps, warmup_steps=5,
                  seed=0, results={})
    ops = kernels()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for size in "sml":
        report["results"][size] = result = bench(ops, size, args.steps)
        report["elapsed_seconds"] = round(time.monotonic() - begin, 2)
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(args.out)
        print(size, report["elapsed_seconds"], result["summary"], flush=True)


if __name__ == "__main__":
    main()
