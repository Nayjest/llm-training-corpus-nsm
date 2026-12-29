"""Three research-only adaptations of the vg1 decoder. See README for the references."""
import math

import torch
from torch import nn
import torch.nn.functional as F

from training.value_gated import ValueGatedLayer

ARMS = ("base", "diff", "hybrid", "streams")
CHUNK = 64


def kernel(q, k, v, mask, blocked):
    """Causal ELU+1 attention with fixed multi-scale decay and a shared denominator.

    The dense path handles padded batches and cached generation at arbitrary lengths.
    The fixed-size training path accumulates a key/value state per 64-token chunk.
    """
    b, h, t, d = q.shape
    length = k.shape[-2]
    q, k = F.elu(q) + 1., F.elu(k) + 1.
    gamma = 1. - 2. ** (-5. - torch.arange(h, device=q.device, dtype=torch.float32))
    if not blocked:
        pos = torch.arange(length, device=q.device)
        age = pos[-t:, None] - pos[None, :]
        decay = gamma[:, None, None] ** age.clamp_min(0)
        allowed = age >= 0
        if mask is not None:
            allowed = allowed & (mask if mask.dtype == torch.bool else mask == 0)
        w = ((q @ k.transpose(-2, -1)).float() * decay).masked_fill(~allowed, 0)
        return ((w / w.sum(-1, keepdim=True).clamp_min(1.e-6)).to(v.dtype) @ v).to(v.dtype)

    c = CHUNK
    n = t // c
    q, k, v = (a.reshape(b, h, n, c, d) for a in (q, k, v))
    # One extra column propagates the normalizer. Keep tensor cores aligned.
    vx = F.pad(v, (0, 8), value=1.)
    i = torch.arange(c, device=q.device)
    g = gamma.view(1, h, 1, 1, 1)
    age = i[:, None] - i[None, :]
    decay = (g ** age.clamp_min(0)).masked_fill(age < 0, 0.)
    local = ((q @ k.transpose(-2, -1)).float() * decay).to(q.dtype) @ vx
    # Prefix states are exclusive. No contribution from the current or future chunks.
    right = (g ** (c - 1 - i[:, None])).to(k.dtype)
    updates = (k * right).transpose(-2, -1) @ vx
    powers = g ** (c * torch.arange(n, device=q.device)[:, None, None])
    acc = torch.cumsum(updates.float() / powers, dim=2) * powers
    past = torch.cat((torch.zeros_like(acc[:, :, :1]), acc[:, :, :-1]), dim=2)
    cross = (q * (g ** (i[:, None] + 1)).to(q.dtype)) @ past.to(q.dtype)
    y = local.float() + cross.float()
    return (y[..., :d] / y[..., d:d+1].clamp_min(1.e-6)).reshape(b, h, t, d).to(q.dtype)


class Route(nn.Module):
    """Two-stream mHC-lite. Mix identity and swap with a token-dependent probability."""
    def __init__(self, width, sign):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(4, 2 * width))
        nn.init.normal_(self.weight, std=.02)
        self.bias = nn.Parameter(torch.tensor([.25 * sign, -3., .5 * sign, -.5 * sign]))

    def read(self, pair):
        flat = torch.cat(pair, dim=-1)
        z = F.rms_norm(flat, (flat.shape[-1],), eps=1.e-6)
        weights = (.01 * F.linear(z, self.weight) + self.bias).sigmoid()
        read, swap, a, b = weights.split(1, dim=-1)
        x, y = pair
        return torch.lerp(x, y, read), (torch.lerp(x, y, swap), torch.lerp(y, x, swap), a, b)

    @staticmethod
    def write(state, update):
        x, y, a, b = state
        return x + (2 * a) * update, y + (2 * b) * update


class TrialLayer(ValueGatedLayer):
    def forward(self, x, phases, mask, cache, depth, first_v):
        b = self.block
        if self.arm == "streams":
            x, residual = self.attention_route.read((x, x) if depth == 0 else x)
        batch, length, width = x.shape
        z = b.attn_norm(x)
        num = 3 if self.arm == "diff" else 2
        projected = b.qkv(z).view(batch, length, num + 1, b.heads, b.dim)
        qk, v = projected[:, :, :num], projected[:, :, num]
        gain = b.qk_gain
        if self.arm == "diff":
            gain = torch.cat((gain[:b.dim], gain))
        qk = (b.qk_norm(qk) * gain.view(num, 1, b.dim)).flatten(2, 3)
        # ELU+1 after RoPE depends on absolute left padding. Linear layers
        # encode relative position with decay alone. Softmax keeps RoPE.
        if self.arm != "hybrid":
            cos, sin = phases
            left, right = qk.chunk(2, dim=-1)
            qk = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
        heads = qk.to(v.dtype).transpose(1, 2).chunk(num, dim=1)
        q, k = heads[0], heads[-1]
        if first_v is None:
            first_v = v
        else:
            v = self.mix_values(z, v, first_v)
        v = v.transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v, depth)
        if self.arm == "hybrid":
            dense_text = mask is None and cache is None and length % CHUNK == 0
            y = kernel(q, k, v, mask, blocked=dense_text)
        else:
            causal = mask is None and length > 1
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
            if self.arm == "diff":
                other = F.scaled_dot_product_attention(heads[1], k, v, attn_mask=mask, is_causal=causal)
                lam = F.linear(z, self.difference).sigmoid().transpose(1, 2).unsqueeze(-1)
                y = y - lam * other
        gate = 2 * F.linear(z, self.gate).sigmoid()
        y = y * gate.transpose(1, 2).unsqueeze(-1)
        update = b.out(y.transpose(1, 2).reshape(batch, length, width))
        if self.arm == "streams":
            pair = Route.write(residual, update)
            x, residual = self.ffn_route.read(pair)
        else:
            x = x + update
        gate, up = b.gate_up(b.ffn_norm(x)).chunk(2, dim=-1)
        delta = b.down(F.silu(gate) * up)
        if self.arm == "streams":
            result = Route.write(residual, delta)
            if self.last:
                result = (result[0] + result[1]) * .5
            return result, first_v
        return x + delta, first_v


@torch.no_grad()
def shrink(block, columns):
    if not columns:
        return
    gate, up = block.gate_up.weight.chunk(2)
    width = gate.shape[0] - columns
    if width <= 0:
        raise ValueError("FFN too narrow")
    block.gate_up.weight = nn.Parameter(torch.cat((gate[:width], up[:width])))
    block.down.weight = nn.Parameter(block.down.weight[:, :width].contiguous())
    block.gate_up.out_features = 2 * width
    block.down.in_features = width


@torch.no_grad()
def variant(net, arm):
    """Spend only the original vg1 parameter budget. Preserve every shared weight."""
    if arm not in ARMS or net.config.attention_dropout:
        raise ValueError(arm)
    if arm == "base":
        return net
    layers = net.model.layers
    d = net.config.hidden_size
    base = sum(p.numel() for p in net.parameters())
    for i, layer in enumerate(layers):
        if arm == "hybrid" and i % 2:
            continue  # alternating linear and softmax, ending with softmax
        layer.__class__ = TrialLayer
        layer.arm, layer.last = arm, i == len(layers)-1
        b = layer.block
        if arm == "diff":
            q, k, v = b.qkv.weight.chunk(3)
            second = torch.empty_like(q).normal_(std=net.config.initializer_range)
            b.qkv.weight = nn.Parameter(torch.cat((q, second, k, v)))
            b.qkv.out_features = 4*d
            layer.difference = nn.Parameter(torch.zeros_like(layer.gate))
        if arm == "streams":
            layer.attention_route = Route(d, 1.)
            layer.ffn_route = Route(d, -1.)
    extra = sum(p.numel() for p in net.parameters()) - base
    units = math.ceil(extra / (3*d*8))
    # Each eight-column step removes 24*d weights. Spread steps across layers.
    for i, layer in enumerate(layers):
        columns = 8 * (((i+1)*units)//len(layers) - (i*units)//len(layers))
        shrink(layer.block, columns)
    assert 0 <= base - sum(p.numel() for p in net.parameters()) < 24*d
    return net
