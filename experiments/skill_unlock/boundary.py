"""The boundary map: which n-by-n products a model of a given depth and
width learns to answer in one pass, by which route, within one budget.

    python -m experiments.skill_unlock.boundary --jobs 4                  # the whole grid
    python -m experiments.skill_unlock.boundary --shard 0 --shards 4      # a quarter of it
    python -m experiments.skill_unlock.boundary --tag probe --sizes 5 --routes direct,trace \\
        --seeds 0 --jobs 4 -- --budget 1000                               # a timing probe

Grid: six models (depth 2, 4, 8, 16 at width 128; width 64 and 256 at
depth 4; heads of 32 dimensions) x sizes 2x2 .. 5x5 x routes x seeds.
The reference model (4 layers, width 128, the one of the pilot) runs
every route; the others run direct, internalize and trace.

Every run is `run.py` in its own process, `--jobs` at a time: these
models are too small to fill a GPU alone. Runs are shared out between
`--shards` by their expected cost (longest first onto the lightest
shard), so every shard computes the same split and a machine can take
one. A run whose JSON exists is skipped, so a stopped grid goes on.
Extra arguments after `--` go to every run.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.skill_unlock.sweep import launch

HERE = Path(__file__).resolve().parent

MODELS = {                      # name: (layers, width)
    "L2d128": (2, 128),
    "L4d128": (4, 128),         # the pilot's model
    "L8d128": (8, 128),
    "L16d128": (16, 128),
    "L4d64": (4, 64),
    "L4d256": (4, 256),
}
REFERENCE = "L4d128"
SIZES = (2, 3, 4, 5)
ROUTES = ("direct", "drills_direct", "internalize", "trace")
SCALE_ROUTES = ("direct", "internalize", "trace")
SEEDS = (0, 1, 2)
BUDGET = 40_000


def grid(models, sizes, routes, seeds) -> list[dict]:
    cells = []
    for model in models:
        for size in sizes:
            for route in routes:
                if model != REFERENCE and route not in SCALE_ROUTES:
                    continue
                for seed in seeds:
                    cells.append({"model": model, "size": size, "route": route, "seed": seed,
                                  "key": f"{model}_{size}x{size}_{route}_s{seed}"})
    return cells


# ms per step of 5x5 direct and 5x5 trace, four runs at once on an RTX 3090 (probe, December 2026)
STEP_MS = {"L2d128": (17, 64), "L4d64": (20, 59), "L4d128": (22, 100),
           "L4d256": (31, 162), "L8d128": (32, 139), "L16d128": (49, 187)}


def cost(cell: dict, budget: int) -> float:
    """A rough guess of a run's seconds, for sharing runs out: the time
    of a step, as measured, times the steps the run may take."""
    direct_ms, trace_ms = STEP_MS[cell["model"]]
    s, route = cell["size"], cell["route"]
    if route == "trace":
        steps, ms = {2: 500, 3: 750, 4: 1000, 5: 1000}[s], trace_ms * (s / 5) ** 1.5
    elif route == "internalize":
        steps, ms = min(budget, {2: 3000, 3: 10000, 4: 30000}.get(s, budget)), 0.6 * trace_ms * (s / 5) ** 1.5
    else:
        steps, ms = min(budget, {2: 4000, 3: 25000}.get(s, budget)), direct_ms * (0.6 + 0.08 * s)
    return steps * ms / 1000


def shard(cells: list[dict], shards: int, index: int, budget: int) -> list[dict]:
    loads = [0.0] * shards
    mine = []
    for cell in sorted(cells, key=lambda c: (-cost(c, budget), c["key"])):
        k = min(range(shards), key=lambda i: (loads[i], i))
        loads[k] += cost(cell, budget)
        if k == index:
            mine.append(cell)
    return mine


def argv_of(cell: dict, out: Path, budget: int, extra: list[str]) -> list[str]:
    layers, width = MODELS[cell["model"]]
    return ["--arm", cell["route"], "--seed", str(cell["seed"]),
            "--n", str(cell["size"]), "--m", str(cell["size"]),
            "--layers", str(layers), "--dim", str(width), "--heads", str(width // 32),
            "--budget", str(budget), "--out", str(out), *extra]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="boundary")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--sizes", default=",".join(map(str, SIZES)))
    ap.add_argument("--routes", default=",".join(ROUTES))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--budget", type=int, default=BUDGET)
    ap.add_argument("--jobs", type=int, default=1, help="runs at once")
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--list", action="store_true", help="print this shard's runs and stop")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    extra = [x for x in a.rest if x != "--"]
    cells = grid(a.models.split(","), [int(s) for s in a.sizes.split(",")],
                 a.routes.split(","), [int(s) for s in a.seeds.split(",")])
    mine = shard(cells, a.shards, a.shard, a.budget)
    outdir = HERE / "results" / a.tag
    todo = [c for c in mine if not (outdir / f"{c['key']}.json").exists()]
    print(f"{a.tag}: shard {a.shard}/{a.shards}: {len(mine)} runs, {len(todo)} to do, "
          f"{a.jobs} at a time", flush=True)
    if a.list:
        for c in mine:
            print(f"  {c['key']:40s} cost {cost(c, a.budget):9.0f}")
        return
    t0 = time.perf_counter()

    def one(cell: dict) -> bool:
        out = outdir / f"{cell['key']}.json"
        ok = launch(argv_of(cell, out, a.budget, extra), log=outdir / "logs" / f"{cell['key']}.log")
        if ok:
            d = json.loads(out.read_text(encoding="utf-8"))
            print(f"{time.perf_counter() - t0:7.0f}s {cell['key']}: {d['steps']} steps "
                  f"in {d['seconds']:.0f} s, direct {d['final'].get('direct')}", flush=True)
        else:
            print(f"{time.perf_counter() - t0:7.0f}s {cell['key']}: failed", flush=True)
        return ok

    with ThreadPoolExecutor(max(1, a.jobs)) as pool:
        done = list(pool.map(one, todo))
    missing = done.count(False)
    print(f"{a.tag}: shard {a.shard}/{a.shards} ended, {missing} run(s) failed", flush=True)
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
