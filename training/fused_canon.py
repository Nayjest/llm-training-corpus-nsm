"""Fused attention RMSNorm + residual Canon-A for dense vg5 text training.

Each program owns one tile of 16 contiguous tokens within one sequence.
Carry three earlier normalized inputs in forward, three future derivatives
in backward. Save only one reciprocal RMS per token. Avoid atomics by
reducing the five parameter gradients from disjoint partial sums.
"""
import torch
import triton
import triton.language as tl


ROWS = 16


@triton.jit
def _normalized(X, row, col, gain, valid, D: tl.constexpr, EPS: tl.constexpr):
    x = tl.load(X + row * D + col, valid & (col < D), 0.)
    scale = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
    return x * scale * gain, scale


@triton.jit
def _forward(X, W, A, Y, Inv, D: tl.constexpr, T: tl.constexpr,
             EPS: tl.constexpr, R: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    tiles: tl.constexpr = (T + R - 1) // R
    start = (pid % tiles) * R
    first = (pid // tiles) * T + start
    col = tl.arange(0, BLOCK)
    gain = tl.load(W + col, col < D, 0.)
    a0 = tl.load(A + col, col < D, 0.)
    a1 = tl.load(A + D + col, col < D, 0.)
    a2 = tl.load(A + 2 * D + col, col < D, 0.)
    a3 = tl.load(A + 3 * D + col, col < D, 0.)

    z3, _ = _normalized(X, first - 3, col, gain, start >= 3, D, EPS)
    z2, _ = _normalized(X, first - 2, col, gain, start >= 2, D, EPS)
    z1, _ = _normalized(X, first - 1, col, gain, start >= 1, D, EPS)
    for i in range(0, R):
        row = first + i
        valid = start + i < T
        z0, scale = _normalized(X, row, col, gain, valid, D, EPS)
        y = z0 + z0 * a0 + z1 * a1 + z2 * a2 + z3 * a3
        tl.store(Y + row * D + col, y, valid & (col < D))
        tl.store(Inv + row, scale, valid)
        z3, z2, z1 = z2, z1, z0


@triton.jit
def _backward(X, W, A, Inv, DY, DX, Partials, D: tl.constexpr, T: tl.constexpr,
              R: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    tiles: tl.constexpr = (T + R - 1) // R
    end = (pid % tiles + 1) * R
    stop = (pid // tiles) * T + end
    col = tl.arange(0, BLOCK)
    mask = col < D
    gain = tl.load(W + col, mask, 0.)
    a0 = tl.load(A + col, mask, 0.)
    a1 = tl.load(A + D + col, mask, 0.)
    a2 = tl.load(A + 2 * D + col, mask, 0.)
    a3 = tl.load(A + 3 * D + col, mask, 0.)

    # The causal filter's transpose is a look-ahead filter in backward.
    # Reverse traversal reuses its three future rows in registers.
    g3 = tl.load(DY + (stop + 2) * D + col, mask & (end + 2 < T), 0.)
    g2 = tl.load(DY + (stop + 1) * D + col, mask & (end + 1 < T), 0.)
    g1 = tl.load(DY + stop * D + col, mask & (end < T), 0.)
    dw = tl.full((BLOCK,), 0., tl.float32)
    da0 = tl.full((BLOCK,), 0., tl.float32)
    da1 = tl.full((BLOCK,), 0., tl.float32)
    da2 = tl.full((BLOCK,), 0., tl.float32)
    da3 = tl.full((BLOCK,), 0., tl.float32)
    for i in range(0, R):
        row = stop - i - 1
        valid = end - i - 1 < T
        offset = row * D + col
        g0 = tl.load(DY + offset, mask & valid, 0.)
        scale = tl.load(Inv + row, valid, 0.)
        unit = tl.load(X + offset, mask & valid, 0.) * scale
        z = unit * gain
        da0 += g0 * z
        da1 += g1 * z
        da2 += g2 * z
        da3 += g3 * z
        dz = g0 + g0 * a0 + g1 * a1 + g2 * a2 + g3 * a3
        dw += dz * unit
        du = dz * gain
        correction = tl.sum(unit * du, axis=0) / D
        dx = (du - unit * correction) * scale
        tl.store(DX + offset, dx, mask & valid)
        g3, g2, g1 = g2, g1, g0

    target = Partials + pid * 5 * D + col
    tl.store(target, dw, mask)
    tl.store(target + D, da0, mask)
    tl.store(target + 2 * D, da1, mask)
    tl.store(target + 3 * D, da2, mask)
    tl.store(target + 4 * D, da3, mask)


class Fused(torch.autograd.Function):
    """All tensors are contiguous FP32. AMP casts in the downstream projections."""

    @staticmethod
    def forward(ctx, x, weight, taps, eps):
        batch, length, width = x.shape
        y = torch.empty_like(x)
        inv = x.new_empty((batch, length))
        ctx.blocks = batch * triton.cdiv(length, ROWS)
        ctx.block = triton.next_power_of_2(width)
        ctx.warps = 2 if width <= 512 else 4
        _forward[(ctx.blocks,)](x, weight, taps, y, inv, width, length, eps, ROWS, ctx.block,
                                num_warps=ctx.warps, num_stages=1)
        ctx.save_for_backward(x, weight, taps, inv)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, taps, inv = ctx.saved_tensors
        _, length, width = x.shape
        dx = torch.empty_like(x)
        partial = x.new_empty((ctx.blocks, 5, width))
        _backward[(ctx.blocks,)](x, weight, taps, inv, dy.contiguous(), dx, partial,
                                 width, length, ROWS, ctx.block, num_warps=ctx.warps, num_stages=1)
        gradients = partial.sum(0)
        return dx, gradients[0], gradients[1:], None
