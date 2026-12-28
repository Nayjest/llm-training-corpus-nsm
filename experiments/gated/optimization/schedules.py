"""One-factor probes for the ten-epoch text recipe."""

from copy import deepcopy
from dataclasses import dataclass


@dataclass
class Probe:
    train: dict
    variant: str = "adamw"
    ema_decay: float | None = None

    def total_steps(self, epoch_steps):
        counts = epoch_steps[:self.train["epochs"]]
        if len(counts) != self.train["epochs"] or any(n <= 0 for n in counts):
            raise ValueError("Provide positive step counts for every requested epoch")
        total = sum(counts)
        if self.train["warmup"] >= int(total * (1 - self.train["decay"])):
            raise ValueError("Warmup must finish before the decay phase")
        return total


def probes(t: dict) -> dict[str, Probe]:
    """Return independent train dictionaries. Use actual packed counts to compute each horizon."""
    if t["epochs"] != 10 or t["decay"] != .2 or t.get("steps") or t.get("plateau"):
        raise ValueError("Expected the fixed ten-epoch recipe with a 20% decay tail")

    def config(**overrides):
        return dict(deepcopy(t), **overrides)

    return {
        "control": Probe(config()),
        "short7": Probe(config(epochs=7, decay=2 / 7)),
        "short8": Probe(config(epochs=8, decay=2 / 8)),
        "higher_lr": Probe(config(lr=1.2 * t["lr"])),
        "earlier_decay": Probe(config(decay=.3)),
        "ema": Probe(config(), ema_decay=.99),
        "muon": Probe(config(), variant="muon"),
    }


def set_lr(opt, step: int, total: int, t: dict) -> float:
    """Apply the trainer's zero-based warmup, hold and decay to all groups."""
    from training.train import lr_at

    lr = lr_at(step, total, t)
    for group in opt.param_groups:
        group["lr"] = lr
    return lr
