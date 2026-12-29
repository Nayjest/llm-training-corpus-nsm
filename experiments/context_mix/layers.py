"""Four independent, budget-matched research variants of the pinned vg1 decoder."""
import math

import torch
from torch import nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from training.model import build, sizes
from training.value_gated import ValueGatedDecoder, ValueGatedLayer

ARMS = ("base", "gqa", "partial", "bigram", "shared")


class PairDecoder(ValueGatedDecoder):
    """Add a small projected lookup of the previous and current token IDs."""

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, use_cache=None):
        if inputs_embeds is not None or input_ids is None:
            raise ValueError("the bigram experiment requires token IDs")
        if use_cache is None:
            use_cache = self.config.use_cache
        cache = past_key_values
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        eos = self.config.eos_token_id
        prev = getattr(cache, "pair_last", None)
        if prev is None:
            prev = torch.full_like(input_ids[:, :1], eos)
        if attention_mask is not None:
            # A padded slot breaks the bigram, including a cached prefix.
            active = attention_mask[:, -input_ids.size(1):].bool()
            current = input_ids.masked_fill(~active, eos)
        else:
            current = input_ids
        if use_cache:
            cache.pair_last = current[:, -1:].clone()
        prev = torch.cat((prev, current[:, :-1]), dim=1)
        buckets = (prev * 4051 + current * 2999) % self.pairs.num_embeddings
        value = self.project(self.pairs(buckets))
        valid = (prev != eos) & (current != eos)
        x = self.embed_tokens(input_ids) + value * valid[..., None] * self.pair_scale
        return super().forward(inputs_embeds=x, attention_mask=attention_mask, position_ids=position_ids,
                               past_key_values=cache, use_cache=use_cache)


class ContextLayer(ValueGatedLayer):
    """Use the vg1 residual and gate paths with one change to attention."""

    def forward(self, x, phases, mask, cache, depth, first_v):
        b = self.block
        batch, length, width = x.shape
        z = b.attn_norm(x)
        grouped = self.arm == "gqa"
        shared = self.arm == "shared"
        read = shared and depth % 2 == 1
        kv = b.heads // 2 if grouped else b.heads
        dim = b.dim
        projected = b.qkv(z).view(batch, length, -1, dim)
        if read:
            first_v, k, v = first_v
            qk = b.qk_norm(projected) * b.qk_gain
        else:
            qk, v = projected.split((b.heads + kv, kv), dim=2)
            normed = b.qk_norm(qk)
            if grouped:
                q0, k0 = normed.split((b.heads, kv), dim=2)
                qk = torch.cat((q0 * b.qk_gain[:dim], k0 * b.qk_gain[dim:]), dim=2)
            else:
                qk = (normed.unflatten(2, (2, kv)) * b.qk_gain.view(2, 1, dim)).flatten(2, 3)

        cos, sin = phases
        if self.arm == "partial":
            # 8 pairs at head_dim 64. Use every fourth original frequency.
            cos, sin = cos[..., ::4], sin[..., ::4]
            left, right, tail = qk.split((dim // 8, dim // 8, 3 * dim // 4), dim=-1)
            qk = torch.cat((left * cos - right * sin, right * cos + left * sin, tail), dim=-1)
        else:
            left, right = qk.chunk(2, dim=-1)
            qk = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
        heads = qk.to(projected.dtype).transpose(1, 2)
        if read:
            q = heads
        else:
            q, k = heads.split((b.heads, kv), dim=1)
            if first_v is None:
                first_v = v
            else:
                v = self.mix_values(z, v, first_v)
            v = v.transpose(1, 2)
            if cache is not None:
                k, v = cache.update(k, v, depth // 2 if shared else depth)
            if shared:
                # The next layer reads the already rotated keys and mixed values
                # from this layer, including the prefix during incremental decoding.
                first_v = (first_v, k, v)

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                           is_causal=mask is None and length > 1, enable_gqa=grouped)
        gate = 2 * F.linear(z, self.gate).sigmoid()
        y = y * gate.transpose(1, 2).unsqueeze(-1)
        x = x + b.out(y.transpose(1, 2).reshape(batch, length, width))
        gate, up = b.gate_up(b.ffn_norm(x)).chunk(2, dim=-1)
        return x + b.down(F.silu(gate) * up), first_v


@torch.no_grad()
def resize_ffn(b, change, std):
    if not change:
        return
    gate, up = b.gate_up.weight.chunk(2)
    d = gate.shape[1]
    width = gate.shape[0] + change
    if width <= 0:
        raise ValueError("insufficient FFN width")

    def fit(rows):
        if change < 0:
            return rows[:width].contiguous()
        return torch.cat((rows, rows.new_empty(change, d).normal_(std=std)))

    b.gate_up.weight = nn.Parameter(torch.cat((fit(gate), fit(up))))
    b.down.weight = nn.Parameter(fit(b.down.weight.T).T.contiguous())
    b.gate_up.out_features, b.down.in_features = 2 * width, width


@torch.no_grad()
def adapt(net, arm):
    if arm not in ARMS or net.config.attention_dropout:
        raise ValueError(arm)
    if arm == "base":
        return net
    model = net.model
    c = net.config
    d, std, n = c.hidden_size, c.initializer_range, len(model.layers)
    baseline = sizes(net)["total"]
    if arm == "bigram":
        model.__class__ = PairDecoder
        rank = d // 16
        model.pairs = nn.Embedding(8192, rank)
        model.project = nn.Linear(rank, d, bias=False)
        model.pairs.weight.normal_(std=std)
        model.project.weight.normal_(std=std)
        model.pair_scale = .25 / (std * math.sqrt(rank))
    else:
        if c.num_attention_heads % 2 or n % 2 or c.head_dim % 8:
            raise ValueError("expected even heads and layers, head dimension divisible by 8")
        for i, layer in enumerate(model.layers):
            layer.__class__ = ContextLayer
            layer.arm = arm
            b = layer.block
            if arm == "gqa":
                q, k, v = b.qkv.weight.chunk(3)
                b.qkv.weight = nn.Parameter(torch.cat((q, k[:d//2], v[:d//2])))
                b.qkv.out_features = 2 * d
            if arm == "shared" and i % 2:
                b.qkv.weight = nn.Parameter(b.qkv.weight[:d].clone())
                b.qkv.out_features = d
                b.qk_gain = nn.Parameter(b.qk_gain[:b.dim].clone())
                b.mix = None
    # Positive for savings, negative for extra parameters. Round down to
    # complete batches of eight SwiGLU channels across the whole decoder.
    units = (baseline - sizes(net)["total"]) // (24 * d)
    for i, layer in enumerate(model.layers):
        change = 8 * (((i + 1) * units) // n - (i * units) // n)
        resize_ffn(layer.block, change, std)
    if not 0 <= baseline - sizes(net)["total"] < 24 * d:
        raise ValueError("parameter ceiling")
    return net


def candidate(cfg, vocab, eos, seed, arm):
    net = build(cfg, vocab, eos, seed)
    budget = sizes(net)["total"]
    return adapt(net, arm), budget


def describe(net, arm):
    c = net.config
    return dict(width=c.hidden_size, layers=len(net.model.layers), heads=c.num_attention_heads,
                head_dim=c.head_dim, ffn=[layer.block.down.in_features for layer in net.model.layers],
                kv_heads=c.num_attention_heads // (2 if arm == "gqa" else 1),
                kv_layers=c.num_hidden_layers // (2 if arm == "shared" else 1),
                rotary_dim=c.head_dim // (4 if arm == "partial" else 1),
                pair_rank=c.hidden_size // 16 if arm == "bigram" else 0)


def cache_bytes(cache):
    """Storage for live key and value tensors, excluding allocator and object overhead."""
    total = 0
    for layer in cache.layers:
        for name in ("keys", "values"):
            x = getattr(layer, name, None)
            if x is not None:
                total += x.numel() * x.element_size()
    return total
