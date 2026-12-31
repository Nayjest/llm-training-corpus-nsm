"""Warm training throughput of several configs and batch sizes, measured one after another
on the same GPU, so that their times compare (docs/proposals/scaling.md, §4.3):

    python -m training.timing training/configs/qwen3-s-c-e10.toml training/configs/qwen3-l-c-e10.toml \\
        --batches 32,64,128 --steps 300 --out training/timing/results

For each config and batch it builds the model, compiles its decoder as a long text run
does (training.train.text_decoder, on Linux with CUDA and BF16), trains `--warm` steps on
random tokens to finish compiling and warming up, then times `--steps` more: steps a
second, tokens a second and peak memory. Random tokens cost what text costs: the shapes
are those of training (full rows of `context` tokens), and the loss and optimiser are the
trainer's. A batch that does not fit is reported as such. The JSON in `--out` names the
GPU, so a launch's runs on other hosts can be scaled by it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import torch

from training import common, train
from training.model import build, sizes

VOCAB = 8192


def measure(cfg: dict, batch: int, warm: int, steps: int, seed: int = 0) -> dict:
    torch._dynamo.reset()                 # each model compiles afresh: nine in one process pass the recompile limit
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    model = build(cfg, VOCAB, 0, seed).to(device)
    model.train()
    t = cfg["train"]
    opt = train.optimizer_of(model, t)
    decoder = train.text_decoder(model, 10_000)          # compiled where a long run is
    context = cfg["model"]["context"]
    g = torch.Generator(device=device).manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()

    def step():
        ids = torch.randint(1, VOCAB, (batch, context), device=device, generator=g)
        loss, _ = train.text_loss(model, decoder, ids, batch, 0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)

    began = time.perf_counter()
    for _ in range(warm):
        step()
    torch.cuda.synchronize()
    warmed = time.perf_counter()
    for _ in range(steps):
        step()
    torch.cuda.synchronize()
    took = time.perf_counter() - warmed
    out = {"batch": batch, "steps_per_second": steps / took, "tokens_per_second": steps * batch * context / took,
           "warm_seconds": warmed - began, "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
           "compiled": decoder is not model.model, "parameters": sizes(model)["total"]}
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("configs", nargs="+", type=Path)
    ap.add_argument("--batches", default="32", help="sequences a step, comma-separated")
    ap.add_argument("--warm", type=int, default=100, help="steps before the timing: compiling and warming up")
    ap.add_argument("--steps", type=int, default=300, help="steps timed")
    ap.add_argument("--out", type=Path, default=common.HERE / "timing" / "results")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("timing needs a CUDA GPU")
    rows = []
    for path in a.configs:
        cfg = tomllib.loads(path.read_text(encoding="utf-8"))
        cfg["model"].setdefault("arch_version", common.arch_version(cfg["model"]["arch"]))
        for batch in (int(b) for b in a.batches.split(",")):
            try:
                row = measure(cfg, batch, a.warm, a.steps)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                row = {"batch": batch, "out_of_memory": True}
            torch.cuda.empty_cache()              # the last model is gone with measure's frame
            row["config"] = path.as_posix()
            rows.append(row)
            print(json.dumps(row), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    common.write_json(a.out / "timing.json", {"environment": common.environment(), "git": common.git()["commit"],
                                              "warm": a.warm, "steps": a.steps, "rows": rows})


if __name__ == "__main__":
    main()
