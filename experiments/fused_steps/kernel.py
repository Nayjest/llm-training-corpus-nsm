"""Exact GEGLU gate used by the earlier FFN microbenchmark."""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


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
