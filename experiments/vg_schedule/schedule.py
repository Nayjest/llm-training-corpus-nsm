"""Training-only changes for the 2 x 2 comparison. No changes to vg1 inference."""
import torch

from training import train

FORK = 5
CAP_EPOCH = 8
CAP = 0.5


def lr_at(step, counts, t, early):
    """Raise the warm-up and first epoch by 20%, return to stock by epoch six."""
    stock = train.lr_at(step, sum(counts), t)
    end = sum(counts[:FORK])
    if not early or step >= end:
        return stock
    fraction = min(1., (end - step) / (end - counts[0]))
    return stock * (1. + .2 * fraction)


def limit_at(step, counts, start):
    """Project after the update at zero-based step. Hold the final limit through chat."""
    begin = sum(counts[:FORK])
    end = sum(counts[:CAP_EPOCH])
    if step < begin:
        raise ValueError("the two continuations must share the entire prefix")
    if step + 1 >= end:
        return CAP
    return CAP + (max(start, CAP) - CAP) * (end - step - 1) / (end - begin)


def mixes(net):
    return [layer.mix for layer in net.model.layers if layer.mix is not None]


class Projection:
    """Bound the *actual* vg1 weights after AdamW, including chat updates."""
    def __init__(self, weights, counts):
        self.weights = weights
        self.counts = counts
        self.start = torch.stack(weights).detach().max().item()
        self.step = sum(counts[:FORK])

    @torch.no_grad()
    def __call__(self, opt, args, kwargs):
        limit = limit_at(self.step, self.counts, self.start)
        torch._foreach_clamp_max_(self.weights, limit)
        self.step += 1
