"""Study-only first-layer value mixing. Rebuild the same arm to reload a state dict."""

import torch
import torch.nn.functional as F
from torch import nn

from training.value_gated import ValueGatedConfig, ValueGatedForCausalLM, ValueGatedLayer


class _MixingConfig(ValueGatedConfig):
    # Keep the production model_type so training.train compiles the same decoder.
    arm: str = "dynamic"

    @property
    def final_ffn_width(self):
        d, n, h = self.hidden_size, self.num_hidden_layers, self.num_attention_heads
        # Each head has an output gate and, after layer zero, a mixing weight or projection.
        extra = n * h * d + (n - 1) * h * (d if self.arm == "dynamic" else 1)
        return 8 * ((3 * d * self.intermediate_size - extra) // (24 * d))


class _MixingLayer(ValueGatedLayer):
    def __init__(self, layer, arm):
        nn.Module.__init__(self)
        self.block, self.gate = layer.block, layer.gate
        if arm == "dynamic":
            self.block.mix = None
            self.value_gate = nn.Parameter(torch.zeros_like(self.gate))
        else:
            # Keep a vector so AdamW excludes these scalars from weight decay.
            self.block.mix = nn.Parameter(self.mix.expand(self.block.heads).clone())
        self.train(layer.training)

    def mix_values(self, z, v, first_v):
        if self.mix is None:
            weight = F.linear(z, self.value_gate).unsqueeze(-1).sigmoid()
        else:
            weight = self.mix.to(v.dtype).unsqueeze(-1)
        return torch.lerp(v, first_v, weight)


@torch.no_grad()
def transform(model: ValueGatedForCausalLM, arm: str) -> ValueGatedForCausalLM:
    """Modify a fresh training.model.build result in place before optimizer_of."""
    if not isinstance(model, ValueGatedForCausalLM):
        raise TypeError("Expected a ValueGatedForCausalLM")
    if arm not in ("dynamic", "head"):
        raise ValueError(f"Unknown mixing arm {arm!r}")
    layers = model.model.layers
    if any(type(layer) is not ValueGatedLayer for layer in layers):
        raise ValueError("Build a fresh model for each arm")

    cfg = _MixingConfig.from_dict(dict(model.config.to_dict(), arm=arm),
                                   attn_implementation=model.config._attn_implementation)
    last, width = layers[-1].block, cfg.final_ffn_width
    if width < last.down.in_features:
        # Trim each packed half separately and the corresponding down columns.
        gate, up = last.gate_up.weight.chunk(2)
        last.gate_up.weight = nn.Parameter(torch.cat((gate[:width], up[:width])))
        last.gate_up.out_features = 2 * width
        last.down.weight = nn.Parameter(last.down.weight[:, :width].contiguous())
        last.down.in_features = width
    for i in range(1, len(layers)):
        layers[i] = _MixingLayer(layers[i], arm)
    model.config = model.model.config = cfg
    return model
