"""Width-four head-wise residual QKV filter, packed as [raw, lag-major weights].

Each program owns one batch row, a tile of positions and all channels of
one head. The input gradient gathers from up to four future outputs. The
bias gradient uses a deterministic second reduction instead of atomics.
"""
import torch
from torch.library import triton_op, wrap_triton
import triton
import triton.language as tl


@triton.jit
def _forward(P, Bias, Y, T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, N: tl.constexpr):
    tile, h, row = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    t = tile*N + tl.arange(0, N)
    channel = h*D + tl.arange(0, D)
    s: tl.constexpr = H*(D+4)
    width: tl.constexpr = H*D
    idx = row*T + t
    src = idx[:, None]*s + channel[None, :]
    acc = tl.load(P + src, t[:, None] < T, 0.).to(tl.float32)
    for lag in tl.static_range(4):
        x = tl.load(P + src - lag*s, ((t >= lag) & (t < T))[:, None], 0.).to(tl.float32)
        a = tl.load(P + idx*s + width + lag*H + h, t < T, 0.).to(tl.float32)
        b = tl.load(Bias + lag*width + channel).to(tl.float32)
        acc += x * (a[:, None] + b[None, :])
    tl.store(Y + idx[:, None]*width + channel[None, :], acc, t[:, None] < T)


@triton.jit
def _backward(P, Bias, G, DP, DB, T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, N: tl.constexpr):
    tile, h, row = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    t = tile*N + tl.arange(0, N)
    channel = h*D + tl.arange(0, D)
    s: tl.constexpr = H*(D+4)
    width: tl.constexpr = H*D
    idx = row*T + t
    src = idx[:, None]*s + channel[None, :]
    dest = idx[:, None]*width + channel[None, :]
    g = tl.load(G + dest, t[:, None] < T, 0.).to(tl.float32)
    dx = g
    for lag in tl.static_range(4):
        woff = idx*s + width + lag*H + h
        b = tl.load(Bias + lag*width + channel).to(tl.float32)
        later = tl.load(G + dest + lag*width, (t + lag < T)[:, None], 0.).to(tl.float32)
        w = tl.load(P + woff + lag*s, t + lag < T, 0.).to(tl.float32)
        dx += later * (w[:, None] + b[None, :])
        prev = tl.load(P + src - lag*s, ((t >= lag) & (t < T))[:, None], 0.).to(tl.float32)
        prod = g * prev
        tl.store(DP + woff, tl.sum(prod, 1), t < T)
        block = row * tl.cdiv(T, N) + tile
        tl.store(DB + (block*4 + lag)*width + channel, tl.sum(prod, 0))
    tl.store(DP + src, dx, t[:, None] < T)


@triton_op("qkv_study::filter", mutates_args={})
def fused(packed: torch.Tensor, bias: torch.Tensor, dim: int) -> torch.Tensor:
    b, t, stride = packed.shape
    h = stride // (dim + 4)
    assert stride == h*(dim+4) and bias.shape == (4*h*dim,)
    assert dim in (32, 64) and packed.is_contiguous() and bias.is_contiguous()
    out = packed.new_empty((b, t, h, dim))
    n = 32
    wrap_triton(_forward)[(triton.cdiv(t, n), h, b)](packed, bias, out, t, h, dim, n, num_warps=4)
    return out


@triton_op("qkv_study::filter_grad", mutates_args={})
def fused_grad(packed: torch.Tensor, bias: torch.Tensor, grad: torch.Tensor,
               dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    b, t, h, _ = grad.shape
    n = 32
    tiles = triton.cdiv(t, n)
    dp = torch.empty_like(packed)
    partial = torch.empty((b*tiles, 4*h*dim), device=packed.device, dtype=torch.float32)
    wrap_triton(_backward)[(tiles, h, b)](packed, bias, grad.contiguous(), dp, partial,
                                         t, h, dim, n, num_warps=4)
    return dp, partial.sum(0).to(bias.dtype)


def _setup(ctx, inputs, output):
    p, bias, ctx.dim = inputs
    ctx.save_for_backward(p, bias)


def _grad(ctx, grad):
    packed, bias = ctx.saved_tensors
    dp, db = fused_grad(packed, bias, grad, ctx.dim)
    return dp, db, None


fused.register_autograd(_grad, setup_context=_setup)
