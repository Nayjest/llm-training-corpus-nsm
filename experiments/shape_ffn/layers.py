"""Paired changes to depth/width or the FFN, with a hard vg1 size ceiling."""
from copy import deepcopy

import torch
from torch import nn
import torch.nn.functional as F

from training.model import build, sizes
from training.value_gated import ValueGatedLayer

ARMS = ("base", "deep", "wide", "geglu", "relu2")


def shape(m, vocab, baseline, direction):
    """Move by one 64-channel head. Keep the FFN expansion ratio close to vg1."""
    d = m["hidden_size"] + direction * m["head_dim"]
    h = m["heads"] + direction
    assert h > 0 and h * m["head_dim"] == d
    # Tied vocabulary and final norm. One value scalar per layer except the first.
    available = baseline - d * (vocab + 1) + 1
    fixed = 4 * d * d + 2 * d + 2 * m["head_dim"] + h * d + 1
    expansion = m["ffn"] / m["hidden_size"]
    n = round(available / (fixed + 3 * d * d * expansion))
    units = (available - n * fixed) // (3 * d * 8)
    widths = [8 * (((i + 1) * units) // n - (i * units) // n) for i in range(n)]
    return d, h, widths


class OtherFFN(ValueGatedLayer):
    """The attention path mirrors the pinned vg1 implementation."""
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
        z = b.ffn_norm(x)
        if self.arm == "geglu":
            gate, up = b.gate_up(z).chunk(2, dim=-1)
            hidden = F.gelu(gate) * up
        else:
            hidden = F.relu(b.expand(z)).square()
        return x + b.down(hidden), first_v


@torch.no_grad()
def trim(block, width):
    gate, up = block.gate_up.weight.chunk(2)
    assert 0 < width <= len(gate)
    block.gate_up.weight = nn.Parameter(torch.cat((gate[:width], up[:width])))
    block.down.weight = nn.Parameter(block.down.weight[:, :width].clone())
    block.gate_up.out_features = 2 * width
    block.down.in_features = width


@torch.no_grad()
def ungate(block):
    """Trade three d x f matrices for two d x (3f/2) with the same random draws."""
    width = block.down.in_features * 3 // 2
    first = block.gate_up.weight
    # Use the surplus input rows for the extra output columns. All are iid
    # with the same initialization scale. No parameters or storage are shared.
    block.expand = block.gate_up
    del block.gate_up
    block.expand.weight = nn.Parameter(first[:width].clone())
    block.expand.out_features = width
    block.down.weight = nn.Parameter(torch.cat((block.down.weight, first[width:].T), dim=1))
    block.down.in_features = width


def describe(net, arm):
    c = net.config
    return dict(width=c.hidden_size, layers=len(net.model.layers), heads=c.num_attention_heads,
                head_dim=c.head_dim, ffn=[layer.block.down.in_features for layer in net.model.layers],
                activation=arm if arm in ("geglu", "relu2") else "swiglu")


def candidate(cfg, vocab, eos, seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    net = build(cfg, vocab, eos, seed)
    budget = sizes(net)["total"]
    if arm in ("deep", "wide"):
        del net
        trial = deepcopy(cfg)
        m = trial["model"]
        d, h, widths = shape(m, vocab, budget, -1 if arm == "deep" else 1)
        # Build a native model with enough rows even after vg1 narrows the
        # final FFN for its gates. Only the trimmed matrices reach the optimizer.
        extra = 8 * ((len(widths) * h * d + len(widths) - 1 + 24*d - 1) // (24*d))
        m.update(hidden_size=d, heads=h, kv_heads=h, layers=len(widths), ffn=max(widths) + extra)
        net = build(trial, vocab, eos, seed)
        for layer, width in zip(net.model.layers, widths, strict=True):
            trim(layer.block, width)
    elif arm != "base":
        for layer in net.model.layers:
            layer.__class__ = OtherFFN
            layer.arm = arm
            if arm == "relu2":
                ungate(layer.block)
    count = sizes(net)["total"]
    if not 0 <= budget - count < .0005 * budget:
        raise ValueError((arm, count, budget))
    if arm in ("geglu", "relu2") and count != budget:
        raise ValueError("FFN size changed")
    return net, budget
