"""Two Gated Delta Rule-2 layers, each paid for by its own FFN. Canon-A everywhere."""
import torch

from training import model
from training.value_gated import ValueGatedConfig


def positions(depth):
    if depth < 3:
        raise ValueError("Placement requires a first attention layer and two recurrent layers")
    return depth // 3, 2 * depth // 3


class PlacementConfig(ValueGatedConfig):
    """Allocate separate recurrent and convolution states at each replaced layer."""

    @property
    def layer_types(self):
        edits = positions(self.num_hidden_layers)
        return ["linear_attention" if i in edits else "hybrid" for i in range(self.num_hidden_layers)]


@torch.no_grad()
def build(cfg, vocab, eos, seed):
    """Start from the same seeded vg3.1 weights used for vg5 initialization."""
    base = dict(cfg, model=dict(cfg["model"], arch_version="3.1"))
    net = model.build(base, vocab, eos, seed)
    config = net.config
    # The causal mask and both HF cache implementations use the config of
    # the model and of the decoder. They share this instance. Never change
    # the global config class used to build the controls.
    config.__class__ = PlacementConfig
    net.model.config = config
    slots = positions(config.num_hidden_layers)
    removed = min(64, *(config.ffn_widths[i] // 16 * 8 for i in slots))
    if not removed:
        raise ValueError("Insufficient FFN width for two delta projections")
    config.delta_rank = 3 * removed // 4
    for i in slots:
        layer = net.model.layers[i]
        model._narrow(layer, config, i, removed)
        layer.edit = layer.edit_projection(config).to(layer.block.out.weight)
    model._install_canon(net)
    return net
