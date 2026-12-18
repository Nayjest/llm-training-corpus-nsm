"""Catalogue S2: where one pass stops, and what longer inputs need.

    python -m experiments.catalogue.limits --list                 # the grid
    python -m experiments.catalogue.limits --shards 20 --shard 0 --jobs 4
    python -m experiments.catalogue.limits --op add --n 3 --m 2 --seed 0 --verbose   # one cell

Three parts, each skill alone on the C1 model (4 layers x 128, bytes):

- `ops`: the answer of a+b, a-b, a//b and a%b in one pass, with a of n
  digits and b of m (1 <= m <= n <= 6), as `Compute: 4821+37.` and
  `< 4858`: how many digits one pass can handle. Pairs held out by a
  sorted key; shapes of fewer than 1,000 pairs are facts, trained in full.
  Multiplication has its own map (skill_unlock section 5.5).
- `scale`: every catalogue skill whose generator takes a size, trained and
  tested at one size at a time (the pilot's small, medium, long,
  extrapolate), in one pass and, where `traces.py` has them, with steps.
- `pos`: the skills C1 learned but lost on longer inputs (F14), trained on
  the usual mix of sizes and tested longer, with no position embedding or
  with rotary positions started at a random place up to 512 in training
  (randomised positions, Ruoss et al. 2023), against C1's rotary positions.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.catalogue import cases as P
from experiments.catalogue.run import BUDGET, HERE, SETTLE, SKILLS, CatalogueRun, make, mistakes
from experiments.catalogue.traces import TRACES
from experiments.skill_unlock.run import encode, parser

OPS = {"add": "+", "sub": "-", "div": "//", "mod": "%"}
SHAPES = tuple((n, m) for n in range(1, 7) for m in range(1, n + 1))
SCALES = ("small", "medium", "long", "extrapolate")
POS_ARMS = {"none": ["--pos", "none"], "rope-offset": ["--rope-offset", "512"]}


def operands(rng: random.Random, n: int, m: int) -> tuple[int, int]:
    """a of n digits (0-9 for one digit), b of m digits and never 0."""
    a = rng.randint(0, 9) if n == 1 else rng.randint(10 ** (n - 1), 10 ** n - 1)
    b = rng.randint(1, 9) if m == 1 else rng.randint(10 ** (m - 1), 10 ** m - 1)
    return a, b


def universe(n: int, m: int) -> int:
    return (10 if n == 1 else 9 * 10 ** (n - 1)) * (9 if m == 1 else 9 * 10 ** (m - 1))


def op_key(op: str, a: int, b: int) -> str:
    return f"{min(a, b)}{OPS[op]}{max(a, b)}" if op == "add" else f"{a}{OPS[op]}{b}"


def op_record(op: str, n: int, m: int, rng: random.Random, split: str) -> tuple[str, str]:
    fact = universe(n, m) < 1000
    while True:
        a, b = operands(rng, n, m)
        if op == "sub" and a < b:
            a, b = b, a
        held = zlib.crc32(op_key(op, a, b).encode()) % 16 == 0
        if fact or held == (split == "test"):
            value = {"add": lambda: a + b, "sub": lambda: a - b,   # only this op: b may be 0 after a swap
                     "div": lambda: a // b, "mod": lambda: a % b}[op]()
            return f"Compute: {a}{OPS[op]}{b}.\n< ", str(value)


class OpRun(CatalogueRun):
    """One operation at one shape; tasks `skill` and `longer` (one more
    digit in a)."""

    def record(self, name: str, rng: random.Random, split: str):
        n = self.a.n + (1 if name == "longer" else 0)
        prompt, output = op_record(self.a.op, n, self.a.m, rng, split)
        return encode(prompt, output, "bytes")


def op_cell(a) -> dict:
    a.vocab, a.pos, a.skill, a.arm = "bytes", "rope", "copy_digits", "canonical"
    run = OpRun(a)
    first = run.phase("skill", {"skill": 1.0}, {"skill": a.threshold}, a.budget, ["skill"])
    if first["passed"]:
        run.phase("settle", {"skill": 1.0}, {}, 0, ["skill"], fixed=SETTLE)
    out = {"exp": "s2", "part": "ops", "op": a.op, "n": a.n, "m": a.m, "seed": a.seed,
           "fact": universe(a.n, a.m) < 1000,
           "params": sum(p.numel() for p in run.model.parameters()),
           "config": {k: v for k, v in vars(a).items() if k != "out"},
           "seconds": round(time.perf_counter() - run.t0, 1), "steps": run.step,
           "steps_to": {"0.9": first["end"] if first["passed"] else None},
           "best": max(r["skill"] for r in run.curve), "final": run.curve[-1]["skill"],
           "longer": run.accuracy("longer"), "curve": run.curve, "mistakes": mistakes(run, "skill")}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("op", "n", "m", "steps_to", "best", "longer", "seconds")}), flush=True)
    return out


def op_parser() -> argparse.ArgumentParser:
    ap = parser()
    ap.add_argument("--op", choices=tuple(OPS), required=True)
    ap.set_defaults(budget=BUDGET, ctx=1024)
    return ap


# --- the grid ----------------------------------------------------------------

def scale_skills() -> list[str]:
    """Skills whose generator takes a size: the same seed gives different
    records at the smallest and the largest."""
    out = []
    for s in SKILLS:
        small = [make(s, "canonical", random.Random(i), "train", "small")[1:] for i in range(30)]
        large = [make(s, "canonical", random.Random(i), "train", "extrapolate")[1:] for i in range(30)]
        if small != large:
            out.append(s)
    return out


def length_losers() -> list[str]:
    """Skills C1 learned in one pass that keep under 10% on longer inputs."""
    out = []
    by: dict[str, list[dict]] = {}
    for p in (HERE / "results" / "c1").glob("c1_*_canonical_s*.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        by.setdefault(r["skill"], []).append(r)
    for s in SKILLS:
        rs = by.get(s, [])
        learned = sum(r["steps_to"]["0.9"] is not None for r in rs) >= 2
        if learned and st.mean(r["longer"] for r in rs) < 0.1:
            out.append(s)
    return out


def grid(seed: int = 0) -> list[dict]:
    cells = [{"part": "ops", "op": op, "n": n, "m": m, "key": f"s2_ops_{op}_{n}x{m}_s{seed}"}
             for op in OPS for n, m in SHAPES]
    for skill in scale_skills():
        arms = ["canonical"] + (["trace"] if skill in TRACES else [])
        cells += [{"part": "scale", "skill": skill, "arm": arm, "scale": sc,
                   "key": f"s2_scale_{skill}_{arm}_{sc}_s{seed}"} for arm in arms for sc in SCALES]
    cells += [{"part": "pos", "skill": skill, "pos": pos, "key": f"s2_pos_{skill}_{pos}_s{seed}"}
              for skill in length_losers() for pos in POS_ARMS]
    for c in cells:
        c["seed"] = seed
    return cells


def cost(cell: dict) -> float:
    if cell["part"] == "ops":
        return 100 + 60 * cell["n"] * cell["m"]
    level = P.CASES[cell["skill"]][0]
    return {"L0": 150, "L1": 250, "L2": 350, "L3": 450, "L4": 450}[level] * (
        1.6 if cell.get("scale") in ("long", "extrapolate") else 1.0)


def shard(cells: list[dict], shards: int, index: int) -> list[dict]:
    loads, mine = [0.0] * shards, []
    for cell in sorted(cells, key=lambda c: (-cost(c), c["key"])):
        k = min(range(shards), key=lambda i: (loads[i], i))
        loads[k] += cost(cell)
        if k == index:
            mine.append(cell)
    return mine


def argv_of(cell: dict, out: Path) -> tuple[str, list[str]]:
    base = ["--seed", str(cell["seed"]), "--out", str(out)]
    if cell["part"] == "ops":
        return "experiments.catalogue.limits", ["--op", cell["op"], "--n", str(cell["n"]),
                                               "--m", str(cell["m"]), *base]
    args = ["--skill", cell["skill"], *base]
    if cell["part"] == "scale":
        return "experiments.catalogue.run", [*args, "--arm", cell["arm"], "--scale", cell["scale"]]
    return "experiments.catalogue.run", [*args, "--arm", "canonical", *POS_ARMS[cell["pos"]]]


def run_launch(module: str, argv: list[str], log: Path, tries: int = 3) -> bool:
    import subprocess
    log.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(tries):
        with log.open("a", encoding="utf-8") as f:
            done = subprocess.run([sys.executable, "-m", module, *argv], stdout=f, stderr=subprocess.STDOUT)
        if done.returncode == 0:
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="limits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    cells = grid(a.seed)
    mine = shard(cells, a.shards, a.shard)
    outdir = HERE / "results" / a.tag
    todo = [c for c in mine if not (outdir / f"{c['key']}.json").exists()]
    parts = {p: sum(c["part"] == p for c in cells) for p in ("ops", "scale", "pos")}
    print(f"{a.tag}: shard {a.shard}/{a.shards}: {len(mine)} of {len(cells)} runs {parts}, {len(todo)} to do, "
          f"about {sum(cost(c) for c in mine) / 3600 / max(1, a.jobs):.1f} h", flush=True)
    if a.list:
        for c in mine:
            print(f"  {c['key']:60s} cost {cost(c):6.0f}")
        return
    t0 = time.perf_counter()

    def one(cell: dict) -> bool:
        out = outdir / f"{cell['key']}.json"
        module, argv = argv_of(cell, out)
        ok = run_launch(module, argv, outdir / "logs" / f"{cell['key']}.log")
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
    if "--op" in sys.argv:
        op_cell(op_parser().parse_args())
    else:
        main()
