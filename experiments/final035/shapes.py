"""One-pass architecture screen. Use the same initialization and readout as vg2.1."""

from copy import deepcopy

import torch
from torch import nn
import torch.nn.functional as F

from training.model import build, sizes
from training.value_gated import ValueGatedLayer

ARMS = ("base", "wide", "mild", "relu2", "lr")


def _reshape(m, vocab, budget, mild):
    """Add one head, retain the previous wide study's depth, or recover one layer."""
    d = m["hidden_size"] + m["head_dim"]
    h = m["heads"] + 1
    # Tied vocabulary and final norm. Only the first block lacks a mix scalar.
    available = budget - d * (vocab + 1) + 1
    fixed = 4 * d * d + 2 * d + 2 * m["head_dim"] + h * d + 1
    expansion = m["ffn"] / m["hidden_size"]
    n = round(available / (fixed + 3 * d * d * expansion)) + int(mild)
    units = (available - n * fixed) // (3 * d * 8)
    widths = [8 * (((i + 1) * units) // n - (i * units) // n) for i in range(n)]
    # Allow for vg2.1 paying for gates and mixing from the final layer at build time.
    extra = 8 * ((n * h * d + n - 1 + 24 * d - 1) // (24 * d))
    m.update(hidden_size=d, heads=h, kv_heads=h, layers=n, ffn=max(widths) + extra)
    return widths


@torch.no_grad()
def _trim(block, width):
    gate, up = block.gate_up.weight.chunk(2)
    if not 0 < width <= len(gate):
        raise ValueError(f"Cannot trim {len(gate)} rows to {width}")
    block.gate_up.weight = nn.Parameter(torch.cat((gate[:width], up[:width])))
    block.down.weight = nn.Parameter(block.down.weight[:, :width].contiguous())
    block.gate_up.out_features = 2 * width
    block.down.in_features = width


class _ReLU2Layer(ValueGatedLayer):
    """Mirror vg2.1 attention through its residual, then use an ungated squared ReLU."""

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
        x = x + b.out(y.transpose(1, 2).reshape(batch, length, width))
        return x + b.down(F.relu(b.expand(b.ffn_norm(x))).square()), first_v


@torch.no_grad()
def _ungate(layer):
    """Redistribute the original iid weights from three d×f matrices to two d×(3f/2)."""
    layer.__class__ = _ReLU2Layer
    layer.geglu = False
    b = layer.block
    width = b.down.in_features * 3 // 2
    first = b.gate_up.weight
    b.expand = b.gate_up
    del b.gate_up
    b.expand.weight = nn.Parameter(first[:width].clone())
    b.expand.out_features = width
    b.down.weight = nn.Parameter(torch.cat((b.down.weight, first[width:].T), dim=1))
    b.down.in_features = width


def describe(net):
    c = net.config
    return dict(width=c.hidden_size, layers=len(net.model.layers), heads=c.num_attention_heads,
                kv_heads=c.num_key_value_heads, head_dim=c.head_dim,
                ffn=[layer.block.down.in_features for layer in net.model.layers],
                activation="geglu" if c.ffn_activation == "gelu" else "relu2")


def candidate(cfg, vocab, eos, seed, arm):
    """In-memory candidates only. The caller selects the production GEGLU backend."""
    if arm not in ARMS:
        raise ValueError(arm)
    net = build(cfg, vocab, eos, seed)
    if getattr(net.config, "ffn_activation", None) != "gelu":
        raise ValueError("This screen requires a GEGLU baseline")
    budget = sizes(net)["total"]
    if arm in ("wide", "mild"):
        del net
        trial = deepcopy(cfg)
        widths = _reshape(trial["model"], vocab, budget, arm == "mild")
        net = build(trial, vocab, eos, seed)
        for layer, width in zip(net.model.layers, widths, strict=True):
            _trim(layer.block, width)
        net.config.intermediate_size = max(widths)
    elif arm == "relu2":
        for layer in net.model.layers:
            _ungate(layer)
        net.config.ffn_activation = "relu2"
        net.config.intermediate_size = net.model.layers[0].block.down.in_features
    count = sizes(net)["total"]
    if not 0 <= budget - count < .0005 * budget or (arm == "relu2" and count != budget):
        raise ValueError((arm, count, budget))
    return net
