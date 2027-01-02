"""Isolated vg6.1 ablations. The default trainer never selects these modules."""
import torch
from torch import nn
from torch.nn import functional as F

from training import train
from training.model import _narrow

ARMS = ("vg61", "bridge", "binding", "refine")


class Binding(nn.Module):
    """Write pairs at two depths. A late content query retrieves only the available prefix."""

    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, 48, bias=False)
        self.key = nn.Linear(width, 48, bias=False)
        self.value = nn.Linear(width, 48, bias=False)
        self.out = nn.Linear(48, width, bias=False)
        for mod in (self.query, self.key, self.value):
            nn.init.normal_(mod.weight, std=.02)
        nn.init.zeros_(self.out.weight)

    def forward(self, x, keys, payload, mask, cache, slot):
        shape = (x.shape[-1],)
        q = self.query(F.rms_norm(x, shape, eps=1e-6)).unsqueeze(1)
        k = self.key(F.rms_norm(keys, shape, eps=1e-6)).unsqueeze(1)
        v = self.value(F.rms_norm(payload, shape, eps=1e-6)).unsqueeze(1)
        q = F.rms_norm(q.float(), (48,), eps=1e-6).to(v.dtype)
        k = F.rms_norm(k.float(), (48,), eps=1e-6).to(v.dtype)
        if cache is not None:
            k, v = cache.update(k, v, slot)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                              is_causal=mask is None and x.shape[1] > 1)
        return self.out(y.squeeze(1))


class Refine(nn.Module):
    """Token-local hard routing to a second application of the same GEGLU.

    The dense training graph has fixed shapes. Use a straight-through
    gradient for skipped tokens. Eager inference projects selected rows only.
    No token's decision depends on any other score in the batch or prefix.
    """

    def __init__(self, width):
        super().__init__()
        self.score = nn.Linear(width, 1, bias=False)
        nn.init.normal_(self.score.weight, std=.02)

    def forward(self, x, block):
        z = block.ffn_norm(x)
        prob = self.score(z).float().sigmoid()
        if self.training:
            scale = torch.where(prob > .5, prob, prob - prob.detach())
            gate, up = block.gate_up(z).chunk(2, dim=-1)
            return x + scale * block.down(F.gelu(gate) * up)
        slots = (prob.flatten() > .5).nonzero(as_tuple=True)[0]
        selected = z.flatten(0, 1).index_select(0, slots)
        gate, up = block.gate_up(selected).chunk(2, dim=-1)
        update = prob.reshape(-1, 1).index_select(0, slots) * block.down(F.gelu(gate) * up)
        return x.flatten(0, 1).index_add(0, slots, update.to(x.dtype)).view_as(x)


@torch.no_grad()
def candidate(cfg, vocab, eos, seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    net = train.build(dict(cfg, model=dict(cfg["model"], arch_version="6.1")), vocab, eos, seed)
    if arm == "vg61":
        return net
    c, dec = net.config, net.model
    if len(c.delta_slots) != 2 or c.delta_slots[-1] >= len(dec.layers)-1:
        raise ValueError("This experiment expects two recurrent layers and a final attention block")
    base = train.sizes(net)["total"]
    d = c.hidden_size
    if arm == "bridge":
        for depth, layer in enumerate(dec.layers):
            layer.capture_anchor = depth in c.delta_slots
            if depth > c.delta_slots[0]:
                layer.anchor_router = nn.Linear(d, c.num_attention_heads, bias=False)
                nn.init.zeros_(layer.anchor_router.weight)
    if arm == "binding":
        c.binding = True
        dec.binding = Binding(d)
    if arm == "refine":
        dec.refine = Refine(d)
    # Eight GEGLU channels pay for 24*d weights. Preserve aligned widths.
    while train.sizes(net)["total"] > base:
        index = max(range(len(dec.layers)), key=c.ffn_widths.__getitem__)
        _narrow(dec.layers[index], c, index, 8)
    return net
