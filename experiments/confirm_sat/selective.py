"""Study-only SAT variant. Apply to a newly built Value + Gated model before AdamW."""

import torch
from torch import nn
from torch.nn import functional as F

from training.value_gated import ValueGatedLayer


class SelectiveLayer(ValueGatedLayer):
    def __init__(self, layer, rng):
        nn.Module.__init__(self)
        self.block = layer.block
        self.block.mix = None
        self.gate = layer.gate
        self.value_gate = nn.Parameter(torch.empty_like(self.gate))
        nn.init.kaiming_uniform_(self.value_gate, a=5 ** .5, generator=rng)

    def mix_values(self, z, v, first_v):
        strength = F.relu(F.linear(z, self.value_gate)).unsqueeze(-1)
        return torch.addcmul(v, first_v, strength)


@torch.no_grad()
def selective(model):
    """Match the parameter budget, initialization and optimizer order at 49df8f83."""
    cfg = model.config
    layers = model.model.layers
    n, heads = len(layers), cfg.num_attention_heads
    # n output gates and n - 1 source gates, paid for by the final SwiGLU.
    width = 8 * ((3 * cfg.intermediate_size - (2 * n - 1) * heads) // 24)
    last = layers[-1].block
    gate, up = last.gate_up.weight.chunk(2)
    last.gate_up.out_features = 2 * width
    last.gate_up.weight = nn.Parameter(torch.cat((gate[:width], up[:width])))
    last.down.in_features = width
    last.down.weight = nn.Parameter(last.down.weight[:, :width].contiguous())
    rng = torch.Generator(device="cpu").manual_seed(torch.initial_seed() ^ 0x534154)
    for i in range(1, n):
        layers[i] = SelectiveLayer(layers[i], rng)
    return model
