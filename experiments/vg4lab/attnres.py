"""Block Attention Residuals for the vg3.1 study.

Kimi Team, arXiv:2603.15031, eq. 6 and fig. 2. A block here is two full
Transformer layers (four residual updates). Each sublayer reads a mixture
of the embedding, completed blocks and any current partial block. The
readout has its own query. The per-read RMSNorm gain folds into the query.
"""
import torch
from torch import nn
import torch.nn.functional as F

from training.value_gated import ValueGatedLayer


def _source(x, eps):
    # The scalar inverse RMS is shared across all subsequent reads.
    x = x.float()
    return x, torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


def _read(blocks, query):
    # Materialize only the scores. Stacking the entire value history would
    # duplicate an increasing number of full [batch, length, width] tensors.
    scores = [(x * query).sum(-1, keepdim=True) * scale for x, scale in blocks]
    weights = torch.cat(scores, dim=-1).softmax(-1).split(1, dim=-1)
    result = blocks[0][0] * weights[0]
    for i in range(1, len(blocks)):
        result = torch.addcmul(result, blocks[i][0], weights[i])
    return result


class _Layer(ValueGatedLayer):
    """Transport depth history between layers for the current token positions only."""

    def forward(self, x, phases, mask, cache, depth, first_v):
        b = self.block
        eps = b.attn_norm.eps
        if depth == 0:
            blocks = (_source(x, eps),)
            partial = None
        else:
            blocks, partial = x
            sources = blocks + (_source(partial, eps),)
            x = _read(sources, self.attn_query)
            if depth % 2 == 0:
                blocks, partial = sources, None

        # The same RoPE, first-layer value residual, KV cache and head gates as vg3.1.
        batch, length, width = x.shape
        z = b.attn_norm(x)
        projected = b.qkv(z).view(batch, length, 3 * b.heads, b.dim)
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
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None and length > 1,
            dropout_p=b.dropout if self.training else 0.)
        gate = 2 * F.linear(z, self.gate).sigmoid()
        y = y * gate.transpose(1, 2).unsqueeze(-1)
        attn = b.out(y.transpose(1, 2).reshape(batch, length, width))
        partial = attn.float() if partial is None else partial + attn

        x = _read(blocks + (_source(partial, eps),), self.ffn_query)
        packed = b.gate_up(b.ffn_norm(x))
        if (self.training_geglu is not None and self.training and torch.is_grad_enabled()
                and packed.is_cuda and packed.dtype == torch.bfloat16 and packed.is_contiguous()
                and 0 < batch * length <= 65535):
            act = self.training_geglu(packed)
        else:
            gate, up = packed.chunk(2, dim=-1)
            act = F.gelu(gate) * up
        partial = partial + b.down(act)
        if self.output_query is not None:
            return _read(blocks + (_source(partial, eps),), self.output_query), first_v
        return (blocks, partial), first_v


@torch.no_grad()
def adapt(net):
    """Adapt a freshly built vg3.1 CPU model before making the optimizer."""
    cfg = net.config
    layers = net.model.layers
    if cfg.ffn_activation != "gelu" or any(type(layer) is not ValueGatedLayer for layer in layers):
        raise ValueError("Expected an unmodified GEGLU Value + Gated model")
    # Two learned d-vectors per layer on average (no query at the token input).
    # Eight fewer FFN channels release 24d parameters in a packed GEGLU.
    trim = 8 * ((2 * len(layers) + 23) // 24)
    index = max(range(len(layers)), key=lambda i: layers[i].block.down.in_features)
    b = layers[index].block
    f = b.down.in_features - trim
    if f < 8:
        raise ValueError("Not enough FFN channels for depth queries")
    gate, up = b.gate_up.weight.chunk(2)
    b.gate_up.weight = nn.Parameter(torch.cat((gate[:f], up[:f])))
    b.gate_up.out_features = 2 * f
    b.down.weight = nn.Parameter(b.down.weight[:, :f].contiguous())
    b.down.in_features = f
    cfg.ffn_widths = [layer.block.down.in_features for layer in layers]
    cfg.intermediate_size = max(cfg.ffn_widths)
    for i, layer in enumerate(layers):
        layer.__class__ = _Layer
        layer.attn_query = nn.Parameter(layer.gate.new_zeros(cfg.hidden_size)) if i else None
        layer.ffn_query = nn.Parameter(layer.gate.new_zeros(cfg.hidden_size))
        layer.output_query = nn.Parameter(layer.gate.new_zeros(cfg.hidden_size)) if i == len(layers) - 1 else None
    return net
