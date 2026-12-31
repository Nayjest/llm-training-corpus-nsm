"""A single Gated Delta Rule-2 block for the vg3.1 screen.

https://arxiv.org/abs/2605.22791, equations 8–12. Keep the existing rotary
projections, Value mixing, output gate and GEGLU in the middle block. Replace
its softmax operator. Use a low-rank gate projection, no local convolution,
and bounded decay for fp32 chunk arithmetic. This is a research-only adapter
for dense training and greedy generation with a growing, left-padded cache.
"""
import torch
from torch import nn
import torch.nn.functional as F

from training.value_gated import ValueGatedLayer
from experiments.vg4lab.canon import local_mix


CHUNK = 64


def _step(q, k, e, z, log_decay, state):
    """One edit, then read. All token tensors have shape [batch, heads, 1, dim]."""
    state = state * log_decay.exp().transpose(-2, -1)
    state = state + k.transpose(-2, -1) @ (z - e @ state)
    return q @ state, state


def _chunks(q, k, e, z, log_decay, state, chunk=CHUNK):
    """Solve all within-chunk edits in parallel. Carry only the boundary state."""
    batch, heads, length, dim = q.shape
    if length == 1:
        return _step(q, k, e, z, log_decay, state)
    chunk = min(chunk, length)
    tail = -length % chunk
    n = (length + tail) // chunk

    def split(t):
        if tail:
            # Artificial suffix tokens leave the memory unchanged.
            t = F.pad(t, (0, 0, 0, tail))
        return t.reshape(batch, heads, n, chunk, dim)

    # In chunk coordinates S_t/gamma_t, the update adds
    # (k_t/gamma_t) (z_t - (e_t * gamma_t)ᵀ S'_{t-1})ᵀ.
    gamma = split(log_decay).cumsum(-2).exp()
    keys = (split(k) / gamma).transpose(-2, -1)
    erase = split(e) * gamma
    query = split(q) * gamma
    # U = Z - E S_start - tril(E Kᵀ, -1) U. Solve once for both
    # right-hand sides, independently of the state entering each chunk.
    lower = (erase @ keys).tril(-1)
    rhs = torch.cat((split(z), erase), -1)
    solved = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
    values, reads = solved.chunk(2, dim=-1)
    scores = (query @ keys).tril()
    outputs = []
    ends = gamma[:, :, :, -1].unsqueeze(-1)
    # Unbind once so backward concatenates the chunk gradients in one pass.
    for u, r, q_i, s, end, k_i in zip(values.unbind(2), reads.unbind(2), query.unbind(2),
                                      scores.unbind(2), ends.unbind(2), keys.unbind(2)):
        edits = u - r @ state
        outputs.append(q_i @ state + s @ edits)
        state = end * (state + k_i @ edits)
    return torch.cat(outputs, dim=-2)[:, :, :length], state


class DeltaLayer(ValueGatedLayer):
    def forward(self, x, phases, mask, cache, depth, first_v):
        b = self.block
        batch, length, width = x.shape
        z = b.attn_norm(x)
        if hasattr(self, "taps"):
            z = local_mix(z, self.taps, mask, cache, depth)
        projected = b.qkv(z).view(batch, length, 3 * b.heads, b.dim)
        qk, v = projected.split((2 * b.heads, b.heads), dim=2)
        qk = b.qk_norm(qk).unflatten(2, (2, b.heads))
        qk = (qk * b.qk_gain.view(2, 1, b.dim)).flatten(2, 3)
        cos, sin = phases
        left, right = qk.chunk(2, dim=-1)
        qk = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
        v = self.mix_values(z, v, first_v).transpose(1, 2)
        gates = self.edit(z).view(batch, length, 3 * b.heads, b.dim).transpose(1, 2)
        # Keep the cumulative decay and triangular solve out of BF16 autocast.
        with torch.autocast(device_type=x.device.type, enabled=False):
            q, k = F.normalize(qk.transpose(1, 2).float(), dim=-1).chunk(2, dim=1)
            erase, write, forget = gates.float().chunk(3, dim=1)
            # Fixed log rate 0 and offset -4. At most exp(8) inverse decay per chunk.
            decay = -F.softplus(forget - 4.0).clamp_max(0.125)
            if mask is not None:
                # The final causal row shows all non-padding keys, including
                # any new suffix in a cached call. Invalid edits are identities.
                valid = mask[:, :, -1, -length:].unsqueeze(-1)
                if valid.dtype != torch.bool:
                    valid = valid == 0
                k = k * valid
                decay = decay * valid
            state = getattr(cache, "delta_state", None) if cache is not None else None
            if state is None:
                state = k.new_zeros((batch, b.heads, b.dim, b.dim))
            y, state = _chunks(q, k, erase.sigmoid() * k, write.sigmoid() * v.float(), decay, state)
            if cache is not None:
                # Layer zero still supplies the sequence length. Only one
                # recurrent layer is installed, and generation is greedy.
                cache.delta_state = state
        gate = 2 * F.linear(z, self.gate).sigmoid()
        y = y.to(v.dtype) * gate.transpose(1, 2).unsqueeze(-1)
        x = x + b.out(y.transpose(1, 2).reshape(batch, length, width))
        packed = b.gate_up(b.ffn_norm(x))
        if (self.training_geglu is not None and self.training and torch.is_grad_enabled()
                and packed.is_cuda and packed.dtype == torch.bfloat16 and packed.is_contiguous()
                and 0 < batch * length <= 65535):
            return x + b.down(self.training_geglu(packed)), first_v
        gate, up = packed.chunk(2, dim=-1)
        return x + b.down(F.gelu(gate) * up), first_v


@torch.no_grad()
def adapt(net):
    """Pay for a rank-48 edit bottleneck with 64 GEGLU channels, exactly."""
    i = len(net.model.layers) // 2
    layer = net.model.layers[i]
    if not layer.geglu or isinstance(layer, DeltaLayer) or i == 0:
        raise ValueError("Expected an unmodified vg3.1 model with a middle GEGLU block")
    b = layer.block
    width = b.out.out_features
    # Small test fixtures can afford fewer channels than the production S/M/L sizes.
    removed = min(64, (b.down.in_features // 16) * 8)
    if not removed:
        raise ValueError("Need at least 16 FFN channels")
    rank = 3 * removed // 4
    f = b.down.in_features - removed
    gate, up = b.gate_up.weight.chunk(2)
    b.gate_up.weight = nn.Parameter(torch.cat((gate[:f], up[:f])))
    b.gate_up.out_features = 2 * f
    b.down.weight = nn.Parameter(b.down.weight[:, :f].contiguous())
    b.down.in_features = f
    net.config.ffn_widths[i] = f
    layer.__class__ = DeltaLayer
    layer.edit = nn.Sequential(nn.Linear(width, rank, bias=False), nn.Linear(rank, 3 * width, bias=False))
    layer.edit.to(b.out.weight)
    return net

