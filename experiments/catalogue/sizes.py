"""Catalogue S1: how small can the model be, and what does the tokenizer cost?

    python -m experiments.catalogue.sizes --list                       # the grid
    python -m experiments.catalogue.sizes --shards 20 --shard 0 --jobs 4

A panel of 26 skills that covers the catalogue's families: sequences,
small arithmetic, column arithmetic, bases, brackets, expressions,
progressions, rings, and the skills that need written steps (in the form
that teaches them: `trace` or `wide`, see `traces.py`). Each is trained
alone, as in C1, at every depth in 1, 2, 4, 8 and every width in 32, 64,
128, 256 (heads = width / 32), on byte tokens. At two sizes the same panel
also runs on the main model's BPE tokenizer, as it is and with each digit
encoded on its own. One seed: this is a screen; the sizes it singles out
get 3 seeds.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from experiments.catalogue import cases as P
from experiments.catalogue.run import HERE, LEVEL_STEPS, launch

# (skill, arm): one-pass skills in `canonical`, multi-step ones in the form that teaches them
PANEL = (
    ("copy_digits", "canonical"), ("reverse_seq", "canonical"), ("count_symbol", "canonical"),
    ("nth_indexed", "canonical"), ("insert_at", "canonical"), ("sort_seq", "canonical"),
    ("add_100", "canonical"), ("sub_small", "canonical"), ("mixed_addsub", "canonical"),
    ("mul_table", "canonical"), ("add_column", "canonical"), ("mul_large_scratch", "canonical"),
    ("hex_dec", "canonical"), ("is_prime", "canonical"), ("gcd_small", "canonical"),
    ("digit_sum", "canonical"), ("paren_balance", "canonical"), ("ring_multiturn", "canonical"),
    ("div_floor", "trace"), ("mul_large", "trace"), ("precedence_expr", "trace"),
    ("paren_expr", "trace"), ("binary_enc", "trace"), ("shift_byte", "trace"),
    ("div_steps", "wide"), ("progressions_nth", "wide"),
)
DEPTHS = (1, 2, 4, 8)
WIDTHS = (32, 64, 128, 256)
TOK_SIZES = ((2, 64), (4, 128))       # where the tokenizers are compared
SEEDS = (0,)


def grid(seeds=SEEDS) -> list[dict]:
    cells = []
    for seed in seeds:
        for layers in DEPTHS:
            for dim in WIDTHS:
                toks = ("bytes", "bpe", "bpe-digits") if (layers, dim) in TOK_SIZES else ("bytes",)
                for tok in toks:
                    for skill, arm in PANEL:
                        cells.append({"skill": skill, "arm": arm, "layers": layers, "dim": dim, "tok": tok,
                                      "seed": seed,
                                      "key": f"s1_{skill}_{arm}_L{layers}d{dim}_{tok}_s{seed}"})
    return cells


def cost(cell: dict) -> float:
    """Rough seconds: the skill's level, times a factor for the model's size."""
    size = cell["layers"] * cell["dim"] ** 2 / (4 * 128 ** 2)
    return LEVEL_STEPS[P.CASES[cell["skill"]][0]] * 0.035 * (0.6 + 0.4 * size) + 60


def shard(cells: list[dict], shards: int, index: int) -> list[dict]:
    loads = [0.0] * shards
    mine = []
    for cell in sorted(cells, key=lambda c: (-cost(c), c["key"])):
        k = min(range(shards), key=lambda i: (loads[i], i))
        loads[k] += cost(cell)
        if k == index:
            mine.append(cell)
    return mine


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="sizes")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    extra = [x for x in a.rest if x != "--"]
    cells = grid([int(s) for s in a.seeds.split(",")])
    mine = shard(cells, a.shards, a.shard)
    outdir = HERE / "results" / a.tag
    todo = [c for c in mine if not (outdir / f"{c['key']}.json").exists()]
    print(f"{a.tag}: shard {a.shard}/{a.shards}: {len(mine)} of {len(cells)} runs, {len(todo)} to do, "
          f"about {sum(cost(c) for c in mine) / 3600 / max(1, a.jobs):.1f} h", flush=True)
    if a.list:
        for c in mine:
            print(f"  {c['key']:56s} cost {cost(c):6.0f}")
        return
    t0 = time.perf_counter()

    def one(cell: dict) -> bool:
        argv = ["--skill", cell["skill"], "--arm", cell["arm"], "--seed", str(cell["seed"]),
                "--layers", str(cell["layers"]), "--dim", str(cell["dim"]),
                "--heads", str(max(1, cell["dim"] // 32)), "--tok", cell["tok"],
                "--out", str(outdir / f"{cell['key']}.json"), *extra]
        ok = launch(argv, outdir / "logs" / f"{cell['key']}.log")
        print(f"{time.perf_counter() - t0:7.0f}s {cell['key']}: {'done' if ok else 'failed'}", flush=True)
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
