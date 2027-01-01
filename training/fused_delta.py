"""Dense training-only Gated DeltaNet-2. Zero initial state, no final state consumer.

Use 32-token chunks and 64 channels per head. FP32 state and storage,
three TF32 products per matrix multiplication. Masks, decoding and arbitrary sequence lengths use _delta_chunks.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _mm(a, b):
    return tl.dot(a, b, input_precision="tf32x3")


@triton.jit
def _prepare(Q, K, E, Log, Gamma, Inverse, Scores, C: tl.constexpr):
    # Work in the same chunk coordinates as _delta_chunks.
    pid = tl.program_id(0)
    i = tl.arange(0, C)
    offset = (pid * C + i[:, None]) * 64 + tl.arange(0, 64)[None, :]
    block = (pid * C + i[:, None]) * C + i[None, :]
    g = tl.exp(tl.cumsum(tl.load(Log + offset), axis=0))
    tl.store(Gamma + offset, g)
    q = tl.load(Q + offset) * g
    k = tl.load(K + offset) / g
    e = tl.load(E + offset) * g
    scores = _mm(q, tl.trans(k))
    tl.store(Scores + block, tl.where(i[:, None] >= i[None, :], scores, 0.))
    # Invert the triangular system by doubling the diagonal block size.
    # Given the two diagonal inverses A and D, the missing lower block
    # is -D B A. Avoid large cancelling powers for nearly identical keys.
    lower = _mm(e, tl.trans(k))
    r, col = i[:, None], i[None, :]
    inv = tl.where(r == col, 1., tl.where((r > col) & (r // 2 == col // 2), -lower, 0.))
    for stage in tl.static_range(1, 5):
        w = 1 << stage
        within = r // (2 * w) == col // (2 * w)
        cross = tl.where(within & (r // w > col // w), -lower, 0.)
        inv += _mm(inv, _mm(cross, inv))
    tl.store(Inverse + block, inv)


@triton.jit
def _forward(Q, K, E, Z, G, Inv, P, States, U, Y, N: tl.constexpr, C: tl.constexpr, V: tl.constexpr):
    head = tl.program_id(0)
    v = tl.program_id(1) * V + tl.arange(0, V)
    d, i = tl.arange(0, 64), tl.arange(0, C)
    state = tl.full((64, V), 0., tl.float32)
    for j in range(N):
        b = head * N + j
        row = b * C + i
        x = row[:, None] * 64 + d[None, :]
        out = row[:, None] * 64 + v[None, :]
        block = row[:, None] * C + i[None, :]
        g = tl.load(G + x)
        q = tl.load(Q + x) * g
        e = tl.load(E + x) * g
        k = tl.load(K + x) / g
        # U = (I+L)^-1 (Z - E S). Only U and the chunk boundary
        # states need to survive this recurrence for backward.
        u = _mm(tl.load(Inv + block), tl.load(Z + out) - _mm(e, state))
        tl.store(U + out, u)
        y = _mm(q, state) + _mm(tl.load(P + block), u)
        tl.store(Y + out, y)
        end = tl.load(G + (b * C + C - 1) * 64 + d)
        state = end[:, None] * (state + _mm(tl.trans(k), u))
        tl.store(States + (b * 64 + d[:, None]) * 64 + v[None, :], state)


@triton.jit
def _reverse(Q, K, E, G, Inv, P, DY, DZ, Grad, N: tl.constexpr, C: tl.constexpr, V: tl.constexpr):
    head = tl.program_id(0)
    v = tl.program_id(1) * V + tl.arange(0, V)
    d, i = tl.arange(0, 64), tl.arange(0, C)
    grad = tl.full((64, V), 0., tl.float32)
    for j in range(N):
        b = (head + 1) * N - 1 - j
        row = b * C + i
        x = row[:, None] * 64 + d[None, :]
        out = row[:, None] * 64 + v[None, :]
        block = row[:, None] * C + i[None, :]
        g = tl.load(G + x)
        q = tl.load(Q + x) * g
        e = tl.load(E + x) * g
        k = tl.load(K + x) / g
        end = tl.load(G + (b * C + C - 1) * 64 + d)
        tl.store(Grad + (b * 64 + d[:, None]) * 64 + v[None, :], grad)
        grad *= end[:, None]
        dy = tl.load(DY + out)
        du = _mm(tl.trans(tl.load(P + block)), dy) + _mm(k, grad)
        dz = _mm(tl.trans(tl.load(Inv + block)), du)
        tl.store(DZ + out, dz)
        grad += _mm(tl.trans(q), dy) - _mm(tl.trans(e), dz)


@triton.jit
def _gradients(Q, K, E, G, U, States, Grad, DY, DZ, DQ, DK, DE, DLog, N: tl.constexpr, C: tl.constexpr):
    b = tl.program_id(0)
    i, d = tl.arange(0, C), tl.arange(0, 64)
    x = (b * C + i[:, None]) * 64 + d[None, :]
    pos = (b * 64 + d[:, None]) * 64 + d[None, :]
    state = tl.load(States + pos - 4096, b % N != 0, 0.)
    u, dy, dz = tl.load(U + x), tl.load(DY + x), tl.load(DZ + x)
    # Implicit differentiation of (I+L) U. Only strict lower
    # entries of L contribute. P includes its diagonal.
    dp = tl.where(i[:, None] >= i[None, :], _mm(dy, tl.trans(u)), 0.)
    dl = tl.where(i[:, None] > i[None, :], -_mm(dz, tl.trans(u)), 0.)
    g = tl.load(G + x)
    k = tl.load(K + x) / g
    dq = _mm(dy, tl.trans(state)) + _mm(dp, k)
    de = _mm(dl, k) - _mm(dz, tl.trans(state))
    tl.store(DQ + x, dq * g)
    tl.store(DE + x, de * g)
    q, e = tl.load(Q + x) * g, tl.load(E + x) * g
    dk = _mm(tl.trans(dp), q) + _mm(tl.trans(dl), e)
    grad = tl.load(Grad + pos)
    end = tl.load(G + (b * C + C - 1) * 64 + d)
    dk += _mm(u, tl.trans(grad)) * end[None, :]
    tl.store(DK + x, dk / g)
    # The end decay scales every state row. Each log decay also
    # contributes to all later log-gammas in its chunk.
    boundary = tl.sum(tl.load(States + pos) * grad, axis=1)
    dlog = tl.cumsum(q * dq + e * de - k * dk, axis=0, reverse=True)
    tl.store(DLog + x, dlog + boundary[None, :])


class Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, e, z, log_decay):
        batch, heads, length, dim = q.shape
        c, v = 32, 16
        n = length // c
        blocks = batch * heads * n
        g, u, y = torch.empty_like(q), torch.empty_like(q), torch.empty_like(q)
        inv = q.new_empty((blocks, c, c))
        scores = torch.empty_like(inv)
        states = q.new_empty((blocks, dim, dim))
        _prepare[(blocks,)](q, k, e, log_decay, g, inv, scores, c, num_warps=4, num_stages=1)
        _forward[(batch * heads, dim // v)](q, k, e, z, g, inv, scores, states, u, y, n, c, v,
                                            num_warps=2, num_stages=1)
        ctx.save_for_backward(q, k, e, g, u, inv, scores, states)
        return y

    @staticmethod
    def backward(ctx, dy):
        q, k, e, g, u, inv, scores, states = ctx.saved_tensors
        batch, heads, length, dim = q.shape
        c, v = 32, 16
        n = length // c
        dy = dy.contiguous()
        dq, dk, de = torch.empty_like(q), torch.empty_like(q), torch.empty_like(q)
        dz, dlog = torch.empty_like(q), torch.empty_like(q)
        grad = torch.empty_like(states)
        _reverse[(batch * heads, dim // v)](q, k, e, g, inv, scores, dy, dz, grad, n, c, v,
                                            num_warps=2, num_stages=1)
        _gradients[(batch * heads * n,)](q, k, e, g, u, states, grad, dy, dz, dq, dk, de, dlog,
                                         n, c, num_warps=8, num_stages=1)
        return dq, dk, de, dz, dlog
