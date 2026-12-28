"""Width-four residual dynamic QKV convolutions for the Value + Gated study.

Sieberling et al., https://arxiv.org/html/2606.03825v2#S2 and Appendix C.
Use the head-wise variant, tying each dynamic filter across one attention
head (32 or 64 channels) and keeping the static bias per channel. Four
shifted slices replace the paper's custom Triton kernel. The input is a
dense stream per row as in training.train.text_loss, or a left-padded
greedy batch with an append-only DynamicCache. Restore state dicts into
another transformed model. A stock Value + Gated export cannot load them.
"""

import torch
import torch.nn.functional as F
from torch import nn

from training.value_gated import ValueGatedLayer


class _ConvLayer(ValueGatedLayer):
    def __init__(self, source, cut):
        # Reuse the paired initialization, including the value mix and gate.
        nn.Module.__init__(self)
        self.block, self.gate = source.block, source.gate
        b = self.block
        d = b.qkv.in_features
        # Predict four coefficients per Q/K/V head in the same matmul as QKV.
        # At step zero only the static bias contributes (Appendix C).
        w = b.qkv.weight
        b.qkv.weight = nn.Parameter(torch.cat((w, w.new_zeros(12 * b.heads, d))))
        b.qkv.out_features = b.qkv.weight.size(0)
        self.conv_bias = nn.Parameter(w.new_empty(12 * d).uniform_(-.5, .5))

        # A SwiGLU unit spans matching gate, up and down slices.
        f = b.down.in_features - cut
        gate, up = b.gate_up.weight.chunk(2)
        b.gate_up.weight = nn.Parameter(torch.cat((gate[:f], up[:f])))
        b.gate_up.out_features = 2 * f
        b.down.weight = nn.Parameter(b.down.weight[:, :f].contiguous())
        b.down.in_features = f
        self.train(source.training)

    def _project(self, z, mask, cache, depth):
        b = self.block
        batch, length, width = z.shape
        raw, weights = b.qkv(z).split((3 * width, 12 * b.heads), dim=-1)
        if mask is not None:
            # With causal SDPA the final query sees all unpadded keys.
            # EOS can be a real token, so checking token IDs would be wrong.
            raw = raw.masked_fill(~mask[:, 0, -1, -length:, None], 0.)
        if cache is not None and cache.get_seq_length(depth):
            window = torch.cat((cache.layers[depth].conv_tail, raw), dim=1)
        else:
            window = F.pad(raw, (0, 0, 3, 0))

        weights = weights.view(batch, length, 4, 3 * b.heads, 1)
        bias = self.conv_bias.to(raw.dtype).view(4, 3 * b.heads, b.dim)
        x = raw.view(batch, length, 3 * b.heads, b.dim)
        history = window.view(batch, length + 3, 3 * b.heads, b.dim)
        for lag in range(4):
            shifted = history[:, 3 - lag:3 - lag + length]
            x = torch.addcmul(x, weights[:, :, lag] + bias[lag], shifted)
        return x, window

    def forward(self, x, phases, mask, cache, depth, first_v):
        # ValueGatedLayer.forward with convolution before QK norm and RoPE.
        b = self.block
        batch, length, width = x.shape
        z = b.attn_norm(x)
        projected, window = self._project(z, mask, cache, depth)
        qk, v = projected.split((2 * b.heads, b.heads), dim=2)
        qk = b.qk_norm(qk).unflatten(2, (2, b.heads))
        qk = (qk * b.qk_gain.view(2, 1, b.dim)).flatten(2, 3)
        cos, sin = phases
        left, right = qk.chunk(2, dim=-1)
        qk = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
        q, k = qk.to(v.dtype).transpose(1, 2).chunk(2, dim=1)
        if first_v is None:
            first_v = v
        else:
            v = self.mix_values(z, v, first_v)
        v = v.transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v, depth)
            # These are raw projections, independent of rotated K and mixed V.
            # Clone to avoid retaining the entire prefill storage.
            cache.layers[depth].conv_tail = window[:, -3:].clone()
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None and length > 1,
            dropout_p=b.dropout if self.training else 0.)
        gate = 2 * F.linear(z, self.gate).sigmoid()
        y = y * gate.transpose(1, 2).unsqueeze(-1)
        x = x + b.out(y.transpose(1, 2).reshape(batch, length, width))
        gate, up = b.gate_up(b.ffn_norm(x)).chunk(2, dim=-1)
        return x + b.down(F.silu(gate) * up), first_v


@torch.no_grad()
def transform(model):
    """Modify a fresh production model before constructing the optimizer."""
    layers = model.model.layers
    if any(type(layer) is not ValueGatedLayer for layer in layers):
        raise TypeError("Expected a fresh Value + Gated model")
    # 12*d*(heads+1) new weights cost 4*(heads+1) FFN units per layer.
    # Round up then down in pairs to keep eight-wide alignment and match
    # the production parameter count exactly at all seven (even) depths.
    units = 4 * (model.config.num_attention_heads + 1)
    for depth, layer in enumerate(layers):
        cut = 8 * ((units + (7 if depth % 2 == 0 else 0)) // 8)
        if cut >= layer.block.down.in_features:
            raise ValueError("Insufficient FFN width for dynamic QKV")
        layers[depth] = _ConvLayer(layer, cut)
    return model
