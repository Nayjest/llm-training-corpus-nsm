"""Fused attention RMSNorm + residual Canon-A for dense vg5 text training.

Each program owns one tile of 16 contiguous tokens within one sequence.
Carry three earlier normalized inputs in forward, three future derivatives
in backward. Save only one reciprocal RMS per token. Avoid atomics by
reducing the five parameter gradients from disjoint partial sums.
"""
import torch
from torch.nn import functional as F

from training.value_gated import ValueGatedLayer, _canon

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


WIDTHS = (320, 448, 576)
ROWS = 16


if triton is not None:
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


def _input(x, norm, taps, training, mask=None, padding=None, cache=None, depth=0):
    """Return activation and a dispatch marker so gpu_check cannot time the fallback."""
    if (triton is not None and training and torch.compiler.is_compiling() and torch.is_grad_enabled()
            and mask is None and padding is None and cache is None and x.is_cuda
            and x.dtype == norm.weight.dtype == taps.dtype == torch.float32
            and x.is_contiguous() and norm.weight.is_contiguous() and taps.is_contiguous()
            and x.shape[-1] in WIDTHS and 0 < x.shape[0] * x.shape[1] <= 65535
            and not torch.are_deterministic_algorithms_enabled()):
        return Fused.apply(x, norm.weight, taps, norm.eps), True
    return _canon(norm(x), taps, padding, cache, depth), False


class _Layer(ValueGatedLayer):
    """Only the normalized Canon input changes from vg5."""

    def forward(self, x, phases, mask, cache, depth, first_v, padding=None):
        b = self.block
        batch, length, width = x.shape
        z, _ = _input(x, b.attn_norm, self.taps, self.training, mask, padding, cache, depth)
        projected = b.qkv(z).view(batch, length, 3 * b.heads, b.dim)
        qk, v = projected.split((2 * b.heads, b.heads), dim=2)
        qk = b.qk_norm(qk).unflatten(2, (2, b.heads))
        qk = (qk * b.qk_gain.view(2, 1, b.dim)).flatten(2, 3)
        cos, sin = phases
        left, right = qk.chunk(2, dim=-1)
        qk = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
        # Each cache slot already holds this layer's mixed values for past tokens.
        if first_v is None:
            first_v = v
        else:
            v = self.mix_values(z, v, first_v)
        v = v.transpose(1, 2)
        if self.edit is not None:
            y = self.delta_attention(z, qk, v, mask, cache, depth)
        else:
            q, k = qk.to(v.dtype).transpose(1, 2).chunk(2, dim=1)
            if cache is not None:
                k, v = cache.update(k, v, depth)
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=mask is None and length > 1,
                dropout_p=b.dropout if self.training else 0.)
        # Zero-initialized gate weights give each head exactly unit amplitude.
        gate = 2 * F.linear(z, self.gate).sigmoid()
        y = y * gate.transpose(1, 2).unsqueeze(-1)
        x = x + b.out(y.transpose(1, 2).reshape(batch, length, width))
        packed = b.gate_up(b.ffn_norm(x))
        # One Triton grid row per token. Keep inference and nonstandard layouts on PyTorch.
        if (self.training_geglu is not None and self.training and torch.is_grad_enabled()
                and packed.is_cuda and packed.dtype == torch.bfloat16 and packed.is_contiguous()
                and 0 < batch * length <= 65535):
            return x + b.down(self.training_geglu(packed)), first_v
        gate, up = packed.chunk(2, dim=-1)
        return x + b.down((F.gelu(gate) if self.geglu else F.silu(gate)) * up), first_v


def adapt(net):
    """Install the training dispatch without changing state, optimizer slots or exports."""
    if not net.config.canon or any(not isinstance(layer, ValueGatedLayer) or layer.taps is None
                                  for layer in net.model.layers):
        raise ValueError("Expected vg5 with Canon-A at every attention layer")
    for layer in net.model.layers:
        layer.__class__ = _Layer
    return net


def gpu_check():
    """Exercise compiled CUDA dispatch, nonzero taps, row boundaries and VJPs."""
    if triton is None or not torch.cuda.is_available():
        raise RuntimeError("The numeric test requires CUDA and Triton")
    compiled = torch.compile(_input, backend="inductor", fullgraph=True, dynamic=False)
    rng = torch.Generator(device="cuda").manual_seed(4107)
    results = []
    for width in WIDTHS:
        # Include sequences with partial final tiles and both sides of each 16-token cut.
        length = 511 if width == 448 else 512
        x = torch.randn((2, length, width), device="cuda", generator=rng, requires_grad=True)
        taps = torch.empty(4, width, device="cuda").normal_(0, .15, generator=rng).requires_grad_()
        norm = torch.nn.RMSNorm(width, eps=1e-6, device="cuda")
        norm.weight.detach().uniform_(.5, 1.5, generator=rng)
        dy = torch.randn((2, length, width), device="cuda", generator=rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            expected = _canon(norm(x), taps)
            actual, active = compiled(x, norm, taps, True)
        if not active:
            raise RuntimeError("RMSNorm + Canon fusion did not dispatch")
        params = (x, norm.weight, taps)
        want = (expected, *torch.autograd.grad(expected, params, dy))
        got = (actual, *torch.autograd.grad(actual, params, dy))
        row = dict(width=width, length=length, active=active)
        for name, value, ref in zip(("y", "dx", "dw", "dtaps"), got, want, strict=True):
            diff = (value.detach() - ref.detach()).abs()
            ratio = float(diff.norm() / ref.detach().norm().clamp_min(1e-12))
            row[name] = dict(rel_l2=ratio, max_abs=float(diff.max()))
            if not ratio < 1e-5:
                raise ArithmeticError(f"GPU parity failed for {width} {name}: {row[name]}")
            torch.testing.assert_close(value, ref, rtol=2e-5, atol=2e-4 if name in ("dw", "dtaps") else 2e-5)
        results.append(row)
    return results
