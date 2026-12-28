"""Two changes to how information crosses a packed decoder. See alternative.md."""

import torch
import torch.nn.functional as F
from torch import nn

from experiments.fast_study.model import Block, ValueForCausalLM


class ParallelBlock(nn.Module):
    """Attention and SwiGLU read the same normalized input. Fuse both ends."""

    def __init__(self, source, *, value=False, index=0):
        super().__init__()
        self.heads, self.dim, self.dropout = source.heads, source.dim, source.dropout
        self.mix = nn.Parameter(torch.tensor(.5)) if value and index else None
        self.norm = source.attn_norm
        self.qk_norm, self.qk_gain = source.qk_norm, source.qk_gain
        self.input_weight = nn.Parameter(torch.cat((source.qkv.weight, source.gate_up.weight)))
        self.output_weight = nn.Parameter(torch.cat((source.out.weight, source.down.weight), dim=1))

    def forward(self, x, phases, mask, cache, depth, first_v):
        batch, length, width = x.shape
        fused = F.linear(self.norm(x), self.input_weight)
        qkv, gate_up = fused.split((3 * width, fused.size(-1) - 3 * width), dim=-1)
        gate, up = gate_up.chunk(2, dim=-1)
        hidden = F.silu(gate) * up

        qk, v = qkv.view(batch, length, 3 * self.heads, self.dim).split((2 * self.heads, self.heads), dim=2)
        qk = self.qk_norm(qk).unflatten(2, (2, self.heads))
        qk = (qk * self.qk_gain.view(2, 1, self.dim)).flatten(2, 3)
        cos, sin = phases
        a, b = qk.chunk(2, dim=-1)
        rotated = torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)
        q, k = rotated.to(v.dtype).transpose(1, 2).chunk(2, dim=1)
        if depth == 0:
            first_v = v
        elif self.mix is not None:
            v = torch.lerp(v, first_v, self.mix.to(v.dtype))
        v = v.transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v, depth)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None and length > 1,
                                           dropout_p=self.dropout if self.training else 0.)
        combined = torch.cat((y.transpose(1, 2).reshape(batch, length, width), hidden), dim=-1)
        return x + F.linear(combined, self.output_weight), first_v


class DepthBlock(nn.Module):
    """Mix the token embedding and completed pairs' residual updates at each boundary."""

    def __init__(self, source, boundary):
        super().__init__()
        self.block = source
        self.eps = source.attn_norm.eps
        self.query = nn.Parameter(torch.zeros_like(source.attn_norm.weight)) if boundary else None

    def forward(self, x, phases, mask, cache, depth, history):
        # The decoder passes this state only along depth, never between calls.
        sources, start = ((x,), x) if history is None else history
        y, _ = self.block(x, phases, mask, cache, depth, None)
        return self._combine(y, sources, start)

    def _combine(self, y, sources, start):
        if self.query is None:
            return y, (sources, start)
        sources = (*sources, y - start)
        values = torch.stack(sources, dim=-2)
        keys = F.rms_norm(values, (values.size(-1),), eps=self.eps)
        logits = F.linear(keys, self.query.unsqueeze(0))
        # Uniform weights recover an ordinary residual sum at initialization.
        weights = logits.float().softmax(dim=-2).to(values.dtype) * len(sources)
        mixed = (weights * values).sum(dim=-2)
        return mixed, (sources, mixed)


class ValueDepthBlock(DepthBlock):
    """Keep the original first-layer values separate from the pair summaries."""

    @property
    def mix(self):
        return self.block.mix

    def forward(self, x, phases, mask, cache, depth, history):
        (sources, start), first_v = (((x,), x), None) if history is None else history
        y, first_v = self.block(x, phases, mask, cache, depth, first_v)
        mixed, pair = self._combine(y, sources, start)
        return mixed, (pair, first_v)


def _trim_ffn(block, count):
    """One complete SwiGLU channel pays for three depth queries."""
    gate, up = block.gate_up.weight.chunk(2)
    if count >= gate.size(0):
        raise ValueError("Insufficient FFN width for depth queries")
    block.gate_up.weight = nn.Parameter(torch.cat((gate[:-count], up[:-count])))
    block.down.weight = nn.Parameter(block.down.weight[:, :-count].clone())
    block.gate_up.out_features -= count * 2
    block.down.in_features -= count


@torch.no_grad()
def transform(model, arm: str):
    """Modify a fresh Packed ×1 or Value ×1 model in place before optimizer setup."""
    if arm == "value_depth":
        if (not isinstance(model, ValueForCausalLM) or not model.config.value_residual
                or model.config.logit_scale != 1. or any(type(layer) is not Block for layer in model.model.layers)):
            raise ValueError("Expected a fresh Value ×1 model")
        layers = model.model.layers
        n, d = len(layers), model.config.hidden_size
        # Value ×1 already removed one 3d-wide channel for its n-1 scalars.
        extra = ((n + 1) // 2 * d + n - 1 + 3 * d - 1) // (3 * d) - 1
        if extra:
            _trim_ffn(layers[-1], extra)
        blocks = [ValueDepthBlock(layer, i % 2 == 0 or i == n) for i, layer in enumerate(layers, 1)]
        model.model.layers = nn.ModuleList(blocks).train(model.training)
        return model
    if (not isinstance(model, ValueForCausalLM) or model.config.value_residual or model.config.logit_scale != 1.
            or any(type(layer) is not Block for layer in model.model.layers)):
        raise ValueError("Expected a fresh Packed ×1 model")
    layers = model.model.layers
    if arm in ("parallel", "hybrid"):
        blocks = [ParallelBlock(layer, value=arm == "hybrid", index=i) for i, layer in enumerate(layers)]
    elif arm in ("factor_value", "fixed"):
        if arm == "factor_value":
            from experiments.fast_study import structural
            structural.transform(model, "factor")
            _trim_ffn(layers[-1], 1)
        for block in layers[1:]:
            if arm == "fixed":
                # Keep the entire FFN and use a constant coefficient.
                del block.mix
                block.register_buffer("mix", torch.tensor(.5))
            else:
                block.mix = nn.Parameter(torch.tensor(.5))
        return model
    elif arm == "attnres":
        queries = (len(layers) + 1) // 2
        _trim_ffn(layers[-1], (queries + 2) // 3)
        blocks = [DepthBlock(layer, i % 2 == 0 or i == len(layers)) for i, layer in enumerate(layers, 1)]
    else:
        raise ValueError(f"Unknown alternative {arm}")
    model.model.layers = nn.ModuleList(blocks).train(model.training)
    return model
