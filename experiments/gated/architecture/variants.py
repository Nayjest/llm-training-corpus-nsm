"""Pre-optimizer, in-place ablations of first-layer value reuse."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from training.value_gated import ValueGatedConfig, ValueGatedForCausalLM, ValueGatedLayer


class _VariantConfig(ValueGatedConfig):
    # An experimental state dict must not masquerade as an ordinary HF checkpoint.
    model_type = "nsm_gated_ablation"
    variant: str = "sat"

    @property
    def final_ffn_width(self):
        n = self.num_hidden_layers
        projections = n if self.variant == "no_value" else 2 * n - 1
        # Each head costs d parameters, each SwiGLU unit releases 3*d.
        return 8 * ((3 * self.intermediate_size - projections * self.num_attention_heads) // 24)


class _VariantLayer(ValueGatedLayer):
    """Reuse the actual block and output gate. Only layers after the first change."""

    def __init__(self, layer, variant, rng):
        nn.Module.__init__(self)
        self.block, self.gate = layer.block, layer.gate
        self.block.mix = None
        self.variant = variant
        self.value_gate = None
        if variant != "no_value":
            # Use a private CPU stream even if the source is already on an accelerator.
            w = torch.zeros(self.gate.shape, device="cpu")
            if variant == "sat":
                # A zero ReLU projection would have zero gradient forever.
                nn.init.kaiming_uniform_(w, a=math.sqrt(5), generator=rng)
            self.value_gate = nn.Parameter(w.to(self.gate))
        self.train(layer.training)

    def forward(self, x, phases, mask, cache, depth, first_v):
        if self.value_gate is None:
            # The stock first-layer path skips mixing completely.
            y, _ = super().forward(x, phases, mask, cache, depth, None)
            return y, None

        # Mirror ValueGatedLayer.forward around the insertion point. The stock
        # layer has no callback between the packed QKV split and cache.update.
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

        logits = F.linear(z, self.value_gate).unsqueeze(-1)
        if self.variant == "sat":
            v = torch.addcmul(v, first_v, F.relu(logits))
        else:
            v = torch.lerp(v, first_v, logits.sigmoid())

        v = v.transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v, depth)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None and length > 1,
            dropout_p=b.dropout if self.training else 0.)
        gate = 2 * F.linear(z, self.gate).sigmoid()
        y = y * gate.transpose(1, 2).unsqueeze(-1)
        x = x + b.out(y.transpose(1, 2).reshape(batch, length, width))
        gate, up = b.gate_up(b.ffn_norm(x)).chunk(2, dim=-1)
        return x + b.down(F.silu(gate) * up), first_v


def _resize_ffn(block, cfg, rng):
    width = cfg.final_ffn_width
    old = block.down.in_features
    if width == old:
        return

    def resize(rows):
        if width < old:
            return rows[:width].clone()
        # At M the removed scalars free one aligned group. The original
        # Qwen3 tail was discarded by from_qwen3, so initialize only new rows.
        extra = torch.empty(width - old, cfg.hidden_size, device="cpu")
        extra.normal_(std=cfg.initializer_range, generator=rng)
        return torch.cat((rows, extra.to(rows)))

    gate, up = block.gate_up.weight.chunk(2, dim=0)
    block.gate_up.weight = nn.Parameter(torch.cat((resize(gate), resize(up))))
    block.gate_up.out_features = 2 * width
    block.down.weight = nn.Parameter(resize(block.down.weight.T).T.contiguous())
    block.down.in_features = width


@torch.no_grad()
def transform(model: ValueGatedForCausalLM, variant: str) -> ValueGatedForCausalLM:
    """Transform a fresh training.model.build result in place, before optimizer_of."""
    if not isinstance(model, ValueGatedForCausalLM):
        raise TypeError("Expected a ValueGatedForCausalLM")
    if variant not in ("sat", "dynamic", "no_value"):
        raise ValueError(f"Unknown value variant {variant!r}")
    if isinstance(model.config, _VariantConfig):
        raise ValueError("Already transformed. Build a fresh model for each arm.")

    cfg = _VariantConfig.from_dict(
        dict(model.config.to_dict(), model_type=_VariantConfig.model_type, variant=variant),
        attn_implementation=model.config._attn_implementation,
    )
    # build() seeds torch. Separate new parameters from both native weights
    # and the subsequent training RNG, including dropout and sampling.
    rng = torch.Generator(device="cpu").manual_seed(torch.initial_seed() ^ 0x534154)
    layers = model.model.layers
    _resize_ffn(layers[-1].block, cfg, rng)
    for i in range(1, len(layers)):
        layers[i] = _VariantLayer(layers[i], variant, rng)
    model.config = model.model.config = cfg
    return model
