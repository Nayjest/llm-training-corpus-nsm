"""Training-only alternatives for the Value + Gated decoder and its tied head."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from training.model import autocast
from training.value_gated import ValueGatedForCausalLM, ValueGatedLayer


class FusedLayer(nn.Module):
    """One weight and one projection. Convert only a private copy before AdamW."""

    def __init__(self, source: ValueGatedLayer):
        super().__init__()
        self.block = b = source.block
        # Both source matrices are in the same AdamW decay group.
        b.qkv.weight = nn.Parameter(torch.cat((b.qkv.weight.detach(), source.gate.detach())))
        b.qkv.out_features = b.qkv.weight.size(0)
        self.train(source.training)

    def forward(self, x, phases, mask, cache, depth, first_v):
        if cache is not None:
            raise ValueError("This benchmark requires use_cache=False")
        b = self.block
        batch, length, width = x.shape
        projected, gates = b.qkv(b.attn_norm(x)).split((3 * width, b.heads), dim=-1)
        # Appending four or six BF16 gates breaks 16-byte row alignment on S/M.
        # Materialize dense rows before the first V reaches CUDA attention.
        if b.heads % 8:
            projected = projected.contiguous()
            gates = gates.contiguous()
        # Keep the control's layout, rotary arithmetic and first-V residual.
        qk, v = projected.view(batch, length, 3 * b.heads, b.dim).split((2 * b.heads, b.heads), dim=2)
        qk = b.qk_norm(qk).unflatten(2, (2, b.heads))
        qk = (qk * b.qk_gain.view(2, 1, b.dim)).flatten(2, 3)
        cos, sin = phases
        left, right = qk.chunk(2, dim=-1)
        qk = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
        q, k = qk.to(v.dtype).transpose(1, 2).chunk(2, dim=1)
        if first_v is None:
            first_v = v
        else:
            v = torch.lerp(v, first_v, b.mix.to(v.dtype))
        y = F.scaled_dot_product_attention(
            q, k, v.transpose(1, 2), attn_mask=mask, is_causal=mask is None and length > 1,
            dropout_p=b.dropout if self.training else 0.)
        y = y * (2 * gates.sigmoid()).transpose(1, 2).unsqueeze(-1)
        x = x + b.out(y.transpose(1, 2).reshape(batch, length, width))
        gate, up = b.gate_up(b.ffn_norm(x)).chunk(2, dim=-1)
        return x + b.down(F.silu(gate) * up), first_v


def fuse_(model: ValueGatedForCausalLM) -> None:
    for index, layer in enumerate(model.model.layers):
        model.model.layers[index] = FusedLayer(layer)


def decoder_for(model, backend=None):
    """Keep shifting, variable-size selection and optimizer outside the graph."""
    if backend is None:
        return model.model
    return torch.compile(model.model, backend=backend, dynamic=False, fullgraph=True)


def backward_head(head, active, targets, chunk_size=0):
    """Return detached mean CE and backpropagate through the entire model once.

    Each chunk contributes its own head gradient (including for a tied embedding).
    Pass the assembled activation gradient through the decoder exactly once.
    """
    count = targets.numel()
    if not count or chunk_size < 0:
        raise ValueError("Expected valid targets and nonnegative chunk size")
    if not chunk_size:
        with autocast(active.device):
            loss = F.cross_entropy(head(active).float(), targets)
        loss.backward()
        return loss.detach()

    total = active.new_zeros((), dtype=torch.float32)
    gradient = torch.empty_like(active)
    for start in range(0, count, chunk_size):
        rows = slice(start, start + chunk_size)
        part = active[rows].detach().requires_grad_()
        with autocast(active.device):
            # Weight the short final chunk by its actual number of targets.
            loss = F.cross_entropy(head(part).float(), targets[rows], reduction="sum") / count
        loss.backward()
        total.add_(loss.detach())
        gradient[rows].copy_(part.grad)
    active.backward(gradient)
    return total


def backward_batch(model, decoder, batch, eos, chunk_size=0):
    """Match training.train's packed, all-token next-token objective."""
    labels = batch.masked_fill(batch < 0, -100)
    ids = batch.masked_fill(batch < 0, eos)
    with autocast(batch.device):
        hidden = decoder(input_ids=ids, use_cache=False).last_hidden_state
        targets = labels[:, 1:]
        keep = targets != -100
        active = hidden[:, :-1][keep]
        selected = targets[keep]
    return backward_head(model.lm_head, active, selected, chunk_size)
