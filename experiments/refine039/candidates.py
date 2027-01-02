"""Binding on top of vg7, and an independent training kernel trial. The default trainer never selects these modules."""
import torch
from torch import nn
from torch.nn import functional as F

from training import train
from training.model import _narrow

ARMS = ("vg7", "combined")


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


@torch.no_grad()
def candidate(cfg, vocab, eos, seed, arm):
    if arm not in (*ARMS, "fused", "vg61"):
        raise ValueError(arm)
    version = "6.1" if arm == "vg61" else 7
    net = train.build(dict(cfg, model=dict(cfg["model"], arch_version=version)), vocab, eos, seed)
    if arm == "fused":
        net.model.refine.use_kernel = True
    if arm != "combined":
        return net
    c, dec = net.config, net.model
    count = train.sizes(net)["total"]
    dec.binding = Binding(c.hidden_size)
    c.binding = True
    # Four width x 48 matrices cost as much as 64 intermediate GEGLU channels.
    for _ in range(8):
        i = max(range(len(dec.layers)), key=c.ffn_widths.__getitem__)
        _narrow(dec.layers[i], c, i, 8)
    assert train.sizes(net)["total"] == count
    return net
