"""One change at a time on vg9. The baseline uses the production builder."""
from copy import deepcopy

import torch
from torch.nn import functional as F

from training import train
from training.value_gated import Binding

ARMS = ("vg9", "wide", "reread")


class ReadAgain(Binding):
    """Use the first retrieval to refine the query. Store only one copy of K,V."""

    def forward(self, x, keys, payload, mask, cache, slot):
        shape = (x.shape[-1],)
        k = self.key(F.rms_norm(keys, shape, eps=1e-6)).unsqueeze(1)
        v = self.value(F.rms_norm(payload, shape, eps=1e-6)).unsqueeze(1)
        k = F.rms_norm(k.float(), (v.size(-1),), eps=1e-6).to(v.dtype)
        if cache is not None:
            k, v = cache.update(k, v, slot)

        def read(state):
            q = self.query(F.rms_norm(state, shape, eps=1e-6)).unsqueeze(1)
            q = F.rms_norm(q.float(), (v.size(-1),), eps=1e-6).to(v.dtype)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                               is_causal=mask is None and x.shape[1] > 1)
            return self.out(y.squeeze(1))

        first = read(x)
        return (first + read(x + first)) * .5


def candidate(cfg, vocab, eos, seed, arm):
    assert train.common.DECODERS["value_gated"][1] == 9
    assert arm in ARMS
    recipe = deepcopy(cfg)
    # vg7 stops just before the builder trades 64 GEGLU channels for Binding.
    recipe["model"]["arch_version"] = 7 if arm == "wide" else 9
    net = train.build(recipe, vocab, eos, seed)
    if arm == "wide":
        net.config.refine_both = True
    if arm == "reread":
        net.model.binding.__class__ = ReadAgain
    assert net.config.refine_both and len(net.config.refine_slots) == 2
    return net


def identical_core(net, baseline):
    # Check every shared parameter including both halves of each packed projection.
    own = net.state_dict()
    for key, original in baseline.state_dict().items():
        if key.startswith("model.binding.") and net.model.binding is None:
            continue
        value = own[key]
        if key.endswith(".gate_up.weight"):
            value = torch.cat([w[:len(original)//2] for w in value.chunk(2)])
        if key.endswith(".down.weight"):
            value = value[:, :original.shape[1]]
        assert torch.equal(original, value), key
    assert train.sizes(net)["total"] == train.sizes(baseline)["total"]
