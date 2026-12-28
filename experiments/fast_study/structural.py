"""In-place architecture experiments for a freshly initialized packed control."""

import math

import torch
import torch.nn.functional as F
from torch import nn


def _units(block):
    gate, up = block.gate_up.weight.chunk(2)
    return gate, up, block.down.weight.T


def _set_units(block, gate, up, down):
    """Replace all three matrices together, before constructing the optimizer."""
    block.gate_up.weight = nn.Parameter(torch.cat((gate, up)))
    block.gate_up.out_features = 2 * len(gate)
    block.down.weight = nn.Parameter(down.T.clone(memory_format=torch.contiguous_format))
    block.down.in_features = len(gate)


def _taper(model):
    layers = model.model.layers
    count = len(layers)
    base = layers[0].down.in_features
    tile = 16 if base >= 32 and base % 16 == 0 else 1
    for i in range(count // 2):
        early, late = layers[i], layers[-1 - i]
        move = tile * round(0.5 * base * math.cos(math.pi * i / (count - 1)) / tile)
        if move:
            donor = _units(late)
            _set_units(early, *(torch.cat((dst, src[-move:])) for dst, src in zip(_units(early), donor)))
            _set_units(late, *(w[:-move] for w in donor))


def _recursive(model):
    layers = list(model.model.layers)
    if len(layers) < 3:
        raise ValueError("recursion requires at least one middle block")
    # ModuleList shares parameter objects. enumerate(layers) still gives every
    # invocation its own KV slot, even on the second pass over the middle.
    order = layers[:1] + layers[1:-1] * 2 + layers[-1:]
    model.model.layers = nn.ModuleList(order)
    model.config.num_hidden_layers = len(order)


class _Tokens(nn.Embedding):
    def __init__(self, base, rank):
        weight = base.weight[:, :rank].clone()
        super().__init__(base.num_embeddings, rank, base.padding_idx, _weight=weight)
        d = base.embedding_dim
        projection = torch.empty(d, rank, device=weight.device, dtype=torch.float32)
        nn.init.orthogonal_(projection, gain=math.sqrt(d / rank))
        self.projection = nn.Parameter(projection.to(weight.dtype))

    def forward(self, ids):
        return F.linear(super().forward(ids), self.projection).to(self.weight.dtype)


class _Head(nn.Module):
    def __init__(self, tokens):
        super().__init__()
        self.weight = tokens.weight
        self.projection = tokens.projection

    def forward(self, x):
        return F.linear(F.linear(x, self.projection.T), self.weight)


def _factor(model):
    base = model.model.embed_tokens
    vocab, d = base.weight.shape
    rank = d // 2
    savings = vocab * (d - rank) - rank * d
    if savings < 3 * d or not rank:
        raise ValueError("vocabulary too small to reinvest in the FFN")
    tokens = _Tokens(base, rank)
    model.model.embed_tokens = tokens
    model.lm_head = _Head(tokens)
    # Distribute whole tiles first. At most one layer has an unaligned tail.
    layers = model.model.layers
    per, extra = divmod(savings // (3 * d), 8 * len(layers))
    for block in layers:
        add = 8 * per + min(8, extra)
        extra -= min(8, extra)
        if add:
            _set_units(block, *(torch.cat((w, w.new_empty(add, d).normal_(std=model.config.initializer_range)))
                                for w in _units(block)))


def _previous_value(v, length, mask):
    """Gather the visible predecessor of each query from the existing KV cache."""
    past = v.size(-2) - length
    prev = v[..., max(past - 1, 0):-1, :]
    if mask is not None:
        # A causal SDPA mask may broadcast the query dimension. Ignore left padding.
        allowed = mask.expand(-1, -1, length, -1).diagonal(past - 1, -2, -1)
        if allowed.dtype != torch.bool:
            allowed = allowed == 0
        prev = prev.masked_fill(~allowed.unsqueeze(-1), 0)
    if past == 0:
        prev = F.pad(prev, (0, 0, 1, 0))
    return prev


class _AttentionEdit(nn.Module):
    """Keep the original value path, then edit the post-SDPA output."""

    def __init__(self, block, gated):
        super().__init__()
        self.block = block
        self.gate = nn.Parameter(block.qkv.weight.new_zeros(block.heads, block.qkv.in_features)) if gated else None

    @property
    def mix(self):
        return self.block.mix

    def forward(self, x, phases, mask, cache, depth, first_v):
        b = self.block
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
        elif b.mix is not None:
            v = torch.lerp(v, first_v, b.mix.to(v.dtype))
        v = v.transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v, depth)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None and length > 1,
                                           dropout_p=b.dropout if self.training else 0.)
        if self.gate is None:
            y = torch.add(y, _previous_value(v, length, mask), alpha=0.25)
        else:
            # Start with exactly unit amplitude, then learn a separate gate per head.
            gate = 2 * F.linear(z, self.gate).sigmoid()
            y = y * gate.transpose(1, 2).unsqueeze(-1)
        x = x + b.out(y.transpose(1, 2).reshape(batch, length, width))
        gate, up = b.gate_up(b.ffn_norm(x)).chunk(2, dim=-1)
        return x + b.down(F.silu(gate) * up), first_v


def _shift(model):
    model.model.layers = nn.ModuleList(_AttentionEdit(b, False) for b in model.model.layers)


def _gated(model):
    layers = model.model.layers
    # One FFN channel costs 3*d parameters. Keep the final FFN tile-aligned.
    if model.config.value_residual:
        # Value already removed one channel. Budget from native width so
        # the gates and L-1 scalars together cost the fewest whole tiles.
        d = model.config.hidden_size
        extra = len(layers) * layers[0].heads * d + len(layers) - 1
        width = 8 * ((3 * d * model.config.intermediate_size - extra) // (24 * d))
    else:
        width = layers[-1].down.in_features - 8 * math.ceil(len(layers) * layers[0].heads / 24)
    if width <= 0:
        raise ValueError("the final FFN cannot pay for the head gates")
    _set_units(layers[-1], *(w[:width] for w in _units(layers[-1])))
    model.model.layers = nn.ModuleList(_AttentionEdit(b, True) for b in layers)


_ARMS = {"taper": _taper, "recursive": _recursive, "factor": _factor, "shift": _shift, "gated": _gated,
         "value_gated": _gated}


@torch.no_grad()
def transform(model, arm: str):
    """Transform a fresh 'packed' model ('value1' for value_gated) before the optimizer."""
    if arm not in _ARMS:
        raise ValueError(f"Unknown structural arm {arm!r}")
    if getattr(model, "structural_arm", None):
        raise ValueError("structural experiments require a fresh model")
    if arm == "value_gated":
        if not model.config.value_residual or model.config.logit_scale != 1.:
            raise ValueError("value_gated requires a fresh value1 model")
    elif model.config.value_residual:
        raise ValueError("structural experiments require a fresh packed control")
    if model.model.embed_tokens.weight is not model.lm_head.weight:
        raise ValueError("expected tied token weights")
    _ARMS[arm](model)
    model.structural_arm = arm
    return model.train(model.training)
