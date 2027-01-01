"""Inference-only study on a loaded vg5 model. Start with a fresh cache.

Repeat the first full-attention block after Delta so it can revisit the
updated representation without writing to Delta memory twice. Keep the
trained pass intact and add just a quarter of the second residual, since
later layers were trained on the single-pass distribution. This costs one
extra attention + FFN evaluation per token, with no new weights.
"""

from copy import deepcopy

import torch

from training.value_gated import ValueGatedConfig, ValueGatedLayer


class _RepeatConfig(ValueGatedConfig):
    @property
    def layer_types(self):
        # Both HF cache implementations allocate by layer_types. Append a
        # KV + Canon slot, leaving all trained indices including Delta intact.
        return [*super().layer_types, "hybrid"]


class _RepeatLayer(ValueGatedLayer):
    def forward(self, x, phases, mask, cache, depth, first_v, padding=None):
        x, first_v = super().forward(x, phases, mask, cache, depth, first_v, padding)
        twice, _ = super().forward(x, phases, mask, cache, self.repeat_slot, first_v, padding)
        return torch.lerp(x, twice, .25), first_v


def adapt(net):
    """Adapt an already loaded vg5 in place. Reapply after loading weights."""
    cfg = deepcopy(net.config)
    layers = net.model.layers
    middle = len(layers) // 2
    if (type(cfg) is not ValueGatedConfig or not cfg.canon or not cfg.delta_rank
            or middle + 1 >= len(layers) or layers[middle].edit is None
            or layers[middle + 1].edit is not None):
        raise ValueError("Expected unmodified vg5 with a full attention layer after Delta")

    # Retain parameter identities and checkpoint keys. The extra pass is
    # local to the layer, so the decoder's masks and first-V path stay intact.
    cfg.__class__ = _RepeatConfig
    net.config = net.model.config = cfg
    layer = layers[middle + 1]
    layer.__class__ = _RepeatLayer
    layer.repeat_slot = len(layers)
    if hasattr(net, "_cache"):
        net._cache = None  # generate() may have saved a shorter static cache.
    return net
