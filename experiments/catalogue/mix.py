"""Catalogue C3: one model for all 81 skills of the pilot. Does the order
in which skills are shown make a model learn more of them sooner?

    python -m experiments.catalogue.mix --schedule graph --seed 0 --verbose
    python -m experiments.catalogue.mix --tag c3 --shards 6 --shard 0 --jobs 4   # one shard of the grid

Every skill is drawn by its own generator in the `canonical` form of
`run.py` (one fixed English prompt per skill, so the prompt names the
skill). Schedules, all with one optimiser and one learning-rate
schedule for the whole run:

    uniform    every skill an equal share, from the first step to the last
    gated      unmastered skills share 80% of each batch; a skill that
               passes its gate moves to the other 20% (replay)
    graph      as gated, but a skill enters only when the pilot's
               prerequisites (`cases.CASES`) have passed their gates, or
               when they have been in training for `--entry-wait` steps
    progress   as gated, but unmastered skills are drawn in proportion to
               how fast their accuracy rose over the last two checks
               (Skill-it style), with a floor

A skill passes its gate at 90% exact on 256 held-out records, checked
every `--eval-every` steps. At the end every skill is tested on 512
held-out records and 256 longer ones. The main measure is the number of
skills that pass, against steps.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from experiments.catalogue import cases as P
from experiments.catalogue.run import SKILLS, is_fact, texts
from experiments.skill_unlock.run import Run, collate, encode, parser

HERE = Path(__file__).resolve().parent
SCHEDULES = ("uniform", "gated", "graph", "progress")
MODELS = {"L4d128": (4, 128), "L4d256": (4, 256)}
SEEDS = (0, 1, 2)
BUDGET = 40_000
REPLAY = 0.2
FLOOR = 0.05


class MixRun(Run):
    """Task names are skills; `longer:<skill>` is the skill's held-out
    problems at the pilot's extrapolate scale."""

    def record(self, name: str, rng: random.Random, split: str):
        skill, scale = (name[7:], "extrapolate") if name.startswith("longer:") else (name, None)
        while True:
            prompt, output = texts(skill, "canonical", rng, split, scale)
            ids, lab = encode(prompt, output, "bytes")
            if len(ids) <= self.a.ctx:
                return ids, lab

    def test_set(self, name: str, n: int | None = None):
        key = (name, n)
        if key not in self.tests:
            rng = random.Random(20_000 + zlib.crc32(name.encode()) % 997)
            self.tests[key] = [self.record(name, rng, "test") for _ in range(n or self.a.test_n)]
        return self.tests[key]

    @torch.no_grad()
    def accuracy_of(self, data) -> float:
        self.model.eval()
        hits = 0
        for i in range(0, len(data), 512):
            ids, lab = collate(data[i:i + 512], self.device)
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                pred = self.model(ids)[:, :-1].argmax(-1)
            tgt = lab[:, 1:]
            hits += int(((pred == tgt) | (tgt == -100)).all(dim=1).sum())
        self.model.train()
        return hits / len(data)


def weights(schedule: str, mastered: set[str], entered: set[str], history: dict[str, list[float]],
            replay: float | str = REPLAY) -> dict[str, float]:
    """The share of each skill in the next batches. `replay` is the share
    of the mastered skills together; `auto` keeps each its uniform share
    (1/81), so the unmastered get only what the mastered no longer need."""
    live = [s for s in SKILLS if s not in mastered and (schedule != "graph" or s in entered)]
    done = [s for s in SKILLS if s in mastered]
    if schedule == "uniform" or not live:
        return {s: 1.0 / len(SKILLS) for s in SKILLS}
    if schedule == "progress":
        rise = {s: max(0.0, h[-1] - h[-3]) if len(h) >= 3 else 1.0 for s, h in
                ((s, history.get(s, [])) for s in live)}
        total = sum(rise.values()) or 1.0
        raw = {s: FLOOR / len(live) + (1 - FLOOR) * rise[s] / total for s in live}
    else:
        raw = {s: 1.0 / len(live) for s in live}
    kept = len(done) / len(SKILLS) if replay == "auto" else float(replay)
    share = 1.0 - (kept if done else 0.0)
    w = {s: share * v for s, v in raw.items()}
    for s in done:
        w[s] = kept / len(done)
    return w


def run_one(a) -> dict:
    a.vocab, a.pos = "bytes", "rope"
    layers, width = MODELS[a.model]
    a.layers, a.dim, a.heads = layers, width, width // 32
    run = MixRun(a)
    for s in SKILLS:
        is_fact(s)  # warm the universe cache before timing
    run.t0 = time.perf_counter()
    needs = {s: set(P.CASES[s][2]) & set(SKILLS) for s in SKILLS}
    mastered: dict[str, int] = {}
    streak: dict[str, int] = {}
    gate = a.gate if a.gate is not None else a.threshold
    entered: dict[str, int] = {s: 0 for s in SKILLS if not needs[s]}
    history: dict[str, list[float]] = {}
    curve = []
    w = weights(a.schedule, set(), set(entered), history, a.keep)
    loss = float("nan")
    while run.step < a.budget:
        loss = run.train_step(w)
        if run.step % a.eval_every:
            continue
        row = {"step": run.step, "loss": round(loss, 4), "sec": round(time.perf_counter() - run.t0, 1)}
        for s in SKILLS:
            if a.schedule == "graph" and s not in entered:
                continue
            acc = run.accuracy_of(run.test_set(s, a.gate_n))
            history.setdefault(s, []).append(acc)
            row[s] = round(acc, 4)
            streak[s] = streak.get(s, 0) + 1 if acc >= gate else 0
            if streak[s] >= a.gate_checks and s not in mastered:
                mastered[s] = run.step
        for s in SKILLS:
            if s in entered:
                continue
            since = max((entered.get(p, run.step) for p in needs[s]), default=0)
            if all(p in mastered for p in needs[s]) or (
                    all(p in entered for p in needs[s]) and run.step - since >= a.entry_wait):
                entered[s] = run.step
        row["mastered"] = len(mastered)
        row["entered"] = len(entered)
        curve.append(row)
        if a.verbose:
            print(json.dumps({k: row[k] for k in ("step", "loss", "sec", "mastered", "entered")}), flush=True)
        w = weights(a.schedule, set(mastered), set(entered), history, a.keep)
    final = {s: run.accuracy_of(run.test_set(s, a.test_n)) for s in SKILLS}
    longer = {s: run.accuracy_of(run.test_set(f"longer:{s}", a.test_n // 2)) for s in SKILLS}
    out = {
        "exp": "c3", "schedule": a.schedule, "model": a.model, "seed": a.seed, "replay": a.keep,
        "params": sum(p.numel() for p in run.model.parameters()),
        "config": {k: v for k, v in vars(a).items() if k != "out"},
        "seconds": round(time.perf_counter() - run.t0, 1), "steps": run.step,
        "mastered_at": mastered, "entered_at": entered, "final": final, "longer": longer,
        "passed_final": sum(v >= a.threshold for v in final.values()), "curve": curve,
    }
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("schedule", "model", "seed", "passed_final", "seconds")}), flush=True)
    return out


# --- the grid, shared out over machines --------------------------------------
def grid(seeds=SEEDS, schedules=SCHEDULES, models=tuple(MODELS), replays=(str(REPLAY),)) -> list[dict]:
    return [{"schedule": sc, "model": m, "seed": seed, "replay": r,
             "key": f"c3_{m}_{sc}_s{seed}" if r == str(REPLAY) else f"c3_{m}_{sc}_r{r}_s{seed}"}
            for seed in seeds for m in models for sc in schedules for r in replays]


def cost(cell: dict) -> float:
    return BUDGET * (0.06 if cell["model"] == "L4d256" else 0.04)


def shard(cells: list[dict], shards: int, index: int) -> list[dict]:
    loads = [0.0] * shards
    mine = []
    for cell in sorted(cells, key=lambda c: (-cost(c), c["key"])):
        k = min(range(shards), key=lambda i: (loads[i], i))
        loads[k] += cost(cell)
        if k == index:
            mine.append(cell)
    return mine


def launch(argv: list[str], log: Path, tries: int = 3) -> bool:
    log.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(tries):
        with log.open("a", encoding="utf-8") as f:
            done = subprocess.run([sys.executable, "-m", "experiments.catalogue.mix", *argv],
                                  stdout=f, stderr=subprocess.STDOUT)
        if done.returncode == 0:
            return True
    return False


def run_parser() -> argparse.ArgumentParser:
    ap = parser()
    ap.add_argument("--schedule", choices=SCHEDULES, required=True)
    ap.add_argument("--keep", default=str(REPLAY),
                    help="share of the batch for the mastered skills, or `auto`: each keeps 1/81")
    ap.add_argument("--model", choices=tuple(MODELS), default="L4d128")
    ap.add_argument("--gate", type=float, default=None,
                    help="accuracy at which a skill counts as mastered (default: --threshold)")
    ap.add_argument("--gate-checks", type=int, default=1,
                    help="checks in a row at or above the gate before a skill counts as mastered")
    ap.add_argument("--gate-n", type=int, default=256, help="held-out records per skill at each check")
    ap.add_argument("--entry-wait", type=int, default=3000,
                    help="graph: steps after its prerequisites entered when a skill enters anyway")
    ap.set_defaults(budget=BUDGET, ctx=1024, eval_every=1000)
    return ap


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="c3")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--schedules", default=",".join(SCHEDULES))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--replays", default=str(REPLAY), help="comma list: shares, or `auto`")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    extra = [x for x in a.rest if x != "--"]
    cells = grid([int(s) for s in a.seeds.split(",")], a.schedules.split(","), a.models.split(","),
                 a.replays.split(","))
    mine = shard(cells, a.shards, a.shard)
    outdir = HERE / "results" / a.tag
    todo = [c for c in mine if not (outdir / f"{c['key']}.json").exists()]
    print(f"{a.tag}: shard {a.shard}/{a.shards}: {len(mine)} runs, {len(todo)} to do, {a.jobs} at a time",
          flush=True)
    if a.list:
        for c in mine:
            print(f"  {c['key']:40s} cost {cost(c):7.0f}")
        return
    t0 = time.perf_counter()

    def one(cell: dict) -> bool:
        argv = ["--schedule", cell["schedule"], "--model", cell["model"], "--seed", str(cell["seed"]),
                "--keep", cell["replay"], "--out", str(outdir / f"{cell['key']}.json"), *extra]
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
    if "--schedule" in sys.argv:
        run_one(run_parser().parse_args())
    else:
        main()
