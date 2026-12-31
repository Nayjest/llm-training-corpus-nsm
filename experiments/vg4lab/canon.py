"""Canon-A(res), Allen-Zhu 4.1, Eq. 4.1 (https://arxiv.org/abs/2512.17351).

One trainable four-tap depthwise causal FIR after each attention RMSNorm.
Use the same mixed state for QKV and head gates. This research branch uses
greedy decoding with DynamicCache, without beam reordering or speculative crops.
"""
import torch
from torch import nn
import torch.nn.functional as F

from training.value_gated import ValueGatedLayer


def local_mix(z, taps, mask=None, cache=None, depth=0):
    """Residual convolution. Retain the last three normalized inputs per cache layer."""
    length = z.shape[1]
    if mask is not None:
        # The last causal query sees all unpadded keys. Zero left pads before
        # the FIR so their residual states cannot leak into the first tokens.
        visible = mask[:, 0, -1, -length:]
        keep = visible if visible.dtype == torch.bool else visible == 0
        z = z.masked_fill(~keep.unsqueeze(-1), 0)
    if cache is None:
        window = F.pad(z, (0, 0, 3, 0))
    else:
        if not hasattr(cache, "_canon_history"):
            cache._canon_history = {}
        history = cache._canon_history.get(depth)
        if history is None or cache.get_seq_length(depth) == 0:
            window = F.pad(z, (0, 0, 3, 0))
        else:
            window = torch.cat((history, z), dim=1)
        cache._canon_history[depth] = window[:, -3:].clone()

    # Fixed shifts let Inductor fuse the multiply-adds without a B×T×4×D tensor.
    y = torch.addcmul(z, z, taps[0])
    y = torch.addcmul(y, window[:, 2:length+2], taps[1])
    y = torch.addcmul(y, window[:, 1:length+1], taps[2])
    return torch.addcmul(y, window[:, :length], taps[3])


class _CanonLayer(ValueGatedLayer):
    """vg3.1 forward with only the normalized attention input changed."""

    def forward(self, x, phases, mask, cache, depth, first_v):
        b = self.block
        batch, length, width = x.shape
        z = local_mix(b.attn_norm(x), self.taps, mask, cache, depth)
        projected = b.qkv(z).view(batch, length, 3 * b.heads, b.dim)
        qk, v = projected.split((2 * b.heads, b.heads), dim=2)
        qk = b.qk_norm(qk).unflatten(2, (2, b.heads))
        qk = (qk * b.qk_gain.view(2, 1, b.dim)).flatten(2, 3)
        cos, sin = phases
        left, right = qk.chunk(2, dim=-1)
        qk = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
        q, k = qk.to(v.dtype).transpose(1, 2).chunk(2, dim=1)
        # Each cache slot already holds this layer's mixed values for past tokens.
        if first_v is None:
            first_v = v
        else:
            v = self.mix_values(z, v, first_v)
        v = v.transpose(1, 2)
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


@torch.no_grad()
def adapt(net, *, hybrid=False):
    """Add zero-initialized filters. Pay for them by trimming the widest GEGLUs."""
    layers = net.model.layers
    from experiments.vg4lab.delta import DeltaLayer
    expected = [ValueGatedLayer] * len(layers)
    if hybrid:
        expected[len(layers) // 2] = DeltaLayer
    if not all(type(layer) is cls and layer.geglu for layer, cls in zip(layers, expected)):
        raise ValueError("Expected unmodified vg3.1 GEGLU layers")
    widths = [layer.block.down.in_features for layer in layers]
    # One group of eight FFN channels costs 24*d, six filters of four taps.
    for _ in range((len(layers) + 5) // 6):
        i = max(range(len(layers)), key=widths.__getitem__)
        width = widths[i] - 8
        if width < 8:
            raise ValueError("Insufficient FFN width for Canon-A")
        b = layers[i].block
        gate, up = b.gate_up.weight.chunk(2)
        b.gate_up.weight = nn.Parameter(torch.cat((gate[:width], up[:width])))
        b.gate_up.out_features = 2 * width
        b.down.weight = nn.Parameter(b.down.weight[:, :width].contiguous())
        b.down.in_features = widths[i] = width
    net.config.ffn_widths = widths
    net.config.intermediate_size = max(widths)
    for layer in layers:
        if type(layer) is ValueGatedLayer:
            layer.__class__ = _CanonLayer
        layer.taps = nn.Parameter(layer.gate.new_zeros(4, net.config.hidden_size))
    return net
