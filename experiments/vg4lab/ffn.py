"""Spend the entire GEGLU projection budget on the middle layers (COLM 2025)."""
import torch
from torch import nn


@torch.no_grad()
def adapt(net):
    # The first and last blocks only update attention. Redistribute the
    # removed channels with their initialization intact. Skip their FFN norms.
    blocks = [layer.block for layer in net.model.layers]
    middle = blocks[1:-1]
    if not middle:
        raise ValueError("the screen requires at least three layers")
    src = [blocks[0], blocks[-1]]
    gates, ups = zip(*(b.gate_up.weight.chunk(2) for b in src))
    gate = torch.cat(gates)
    up = torch.cat(ups)
    down = torch.cat([b.down.weight for b in src], 1)
    units = len(gate) // 8
    for b in src:
        b.gate_up = b.down = b.ffn_norm = None
    for i, b in enumerate(middle):
        a, z = (i * units // len(middle))*8, ((i+1) * units // len(middle))*8
        g, u = b.gate_up.weight.chunk(2)
        b.gate_up.weight = nn.Parameter(torch.cat([g, gate[a:z], u, up[a:z]]))
        b.gate_up.out_features = len(b.gate_up.weight)
        b.down.weight = nn.Parameter(torch.cat([b.down.weight, down[:, a:z]], 1))
        b.down.in_features = b.down.weight.shape[1]
    net.config.ffn_widths = [b.down.in_features if b.down is not None else 0 for b in blocks]
    net.config.intermediate_size = max(net.config.ffn_widths)
    return net
