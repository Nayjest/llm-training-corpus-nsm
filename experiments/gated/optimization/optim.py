"""Selective Muon and parameter EMA for experiments with the packed decoder."""

from contextlib import contextmanager

import torch
from torch import nn


class _Hybrid(torch.optim.Optimizer):
    """Use one PyTorch checkpoint, LR interface and gradient reset for both algorithms."""

    def __init__(self, adam, muon):
        super().__init__(adam.param_groups + muon.param_groups, defaults={})
        self._adam = adam
        self._muon = muon
        self._bind()

    def _bind(self):
        # load_state_dict replaces both the dictionaries and state mapping.
        # Both algorithms need the same live objects as the trainer.
        self._adam.param_groups = self.param_groups[:-1]
        self._muon.param_groups = self.param_groups[-1:]
        self._adam.state = self._muon.state = self.state

    def load_state_dict(self, state_dict):
        groups = state_dict["param_groups"]
        if len(groups) != len(self.param_groups) or any(
            old.get("param_names") != new["param_names"] or old.get("algorithm") != new["algorithm"]
            for old, new in zip(groups, self.param_groups)
        ):
            raise ValueError("Incompatible Muon/AdamW checkpoint groups")
        super().load_state_dict(state_dict)
        self._bind()

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._adam.step()
        self._muon.step()
        return loss


def optimizer_of(model, t: dict, variant: str = "adamw") -> torch.optim.Optimizer:
    """Drop-in factory for training.train. The trainer writes the base LR to every group."""
    if variant == "adamw":
        from training.train import optimizer_of as baseline

        return baseline(model, t)
    if variant != "muon":
        raise ValueError(f"Unknown optimizer variant {variant!r}")
    if not hasattr(torch.optim, "Muon"):
        raise RuntimeError("The muon probe requires torch.optim.Muon")

    # The small attention gate is a separate Parameter. gate_up is the large
    # fused SwiGLU projection. Unknown tensors stay on the AdamW path.
    projections = {id(layer.weight) for name, layer in model.named_modules()
                   if isinstance(layer, nn.Linear) and name.split(".")[-1] in {"qkv", "out", "gate_up", "down"}}
    projections -= {id(layer.weight) for layer in model.modules() if isinstance(layer, nn.Embedding)}
    decay, rest, matrices = [], [], []
    for name, param in model.named_parameters():  # tied embedding appears once
        if not param.requires_grad:
            continue
        if param.ndim == 2 and id(param) in projections:
            matrices.append((name, param))
        elif param.ndim >= 2:
            decay.append((name, param))
        else:
            rest.append((name, param))
    if not matrices:
        raise ValueError("No packed transformer projections found for Muon")

    def group(named, algorithm, wd):
        return dict(params=[p for _, p in named], param_names=[n for n, _ in named],
                    algorithm=algorithm, weight_decay=wd)

    wd = t["weight_decay"]
    adam = torch.optim.AdamW([group(decay, "adamw", wd), group(rest, "adamw", 0.)],
                             lr=t["lr"], betas=tuple(t["betas"]), eps=1e-8,
                             fused=next(model.parameters()).is_cuda)
    muon = torch.optim.Muon([group(matrices, "muon", wd)], lr=t["lr"],
                            momentum=.95, nesterov=True, adjust_lr_fn="match_rms_adamw")
    return _Hybrid(adam, muon)


class EMA:
    """FP32 running parameter averages. Start from the first completed update."""

    def __init__(self, model, decay=.99):
        if not 0 <= decay < 1:
            raise ValueError("Expected 0 <= EMA decay < 1")
        self.decay = decay
        self.updates = 0
        self.shadow = {n: p.detach().to(dtype=torch.float32, copy=True)
                       for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        for name, param in model.named_parameters():
            if name in self.shadow:
                if self.updates:
                    self.shadow[name].lerp_(param.float(), 1 - self.decay)
                else:
                    self.shadow[name].copy_(param)
        self.updates += 1

    @contextmanager
    def average_parameters(self, model):
        """Temporarily use the averages for evaluation, preserving ties and optimizer state."""
        live = {n: p.detach() for n, p in model.named_parameters() if n in self.shadow}
        saved = {n: p.clone() for n, p in live.items()}
        try:
            for name, param in live.items():
                param.copy_(self.shadow[name])
            yield model
        finally:
            for name, param in live.items():
                param.copy_(saved[name])

    def state_dict(self):
        return dict(decay=self.decay, updates=self.updates, shadow=self.shadow)

    def load_state_dict(self, state):
        source = state["shadow"]
        if source.keys() != self.shadow.keys() or any(
            source[n].shape != p.shape for n, p in self.shadow.items()
        ):
            raise ValueError("Incompatible EMA checkpoint")
        for name, param in self.shadow.items():
            param.copy_(source[name])
        self.decay, self.updates = state["decay"], state["updates"]
