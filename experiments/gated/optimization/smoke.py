"""Exercise three isolated LR positions on a tiny CPU decoder with synthetic tokens."""

import math
import tomllib
from pathlib import Path

import torch

from experiments.gated.optimization import EMA, optimizer_of, probes, set_lr
from training.model import build

CONFIGS = Path(__file__).resolve().parents[3] / "training" / "configs"
IDS = torch.tensor([[1, 2, 3, 5, 8, 13, 21, 34], [2, 4, 6, 8, 10, 12, 14, 16]])


def recipe(size="s"):
    stem = "xs" if size == "xs" else size + "-c-e10"
    return tomllib.loads((CONFIGS / f"qwen3-{stem}.toml").read_text(encoding="utf-8"))


def tiny():
    cfg = recipe()
    cfg["model"].update(hidden_size=32, heads=2, kv_heads=2, head_dim=16, ffn=64, layers=2, context=32)
    return build(cfg, vocab=41, eos=0, seed=42).cpu().train()


def update(model, opt, t, step, total, ema=None):
    lr = set_lr(opt, step, total, t)
    loss = model(IDS, labels=IDS, use_cache=False).loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), t["clip"], error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
    if ema is not None:
        ema.update(model)
    if not math.isfinite(loss.item()):
        raise ValueError("Non-finite CPU loss")
    return lr, loss.item()


def main():
    print(f"torch {torch.__version__}, CPU, two blocks, synthetic tokens")
    for name, case in probes(recipe()["train"]).items():
        model = tiny()
        opt = optimizer_of(model, case.train, case.variant)
        ema = EMA(model, case.ema_decay) if case.ema_decay is not None else None
        total = case.total_steps([100] * 10)
        rates, losses = [], []
        for step in (0, case.train["warmup"], total - 50):
            lr, loss = update(model, opt, case.train, step, total, ema)
            rates.append(f"{lr:.6f}")
            losses.append(f"{loss:.5f}")
        print(name, "LR", *rates, "loss", *losses)
        if ema is not None:
            with ema.average_parameters(model), torch.no_grad():
                logits = model(IDS, use_cache=False).logits
                if not torch.isfinite(logits).all():
                    raise ValueError("Non-finite EMA output")


if __name__ == "__main__":
    main()
