"""Catalogue C2: do the pilot's prerequisites make a skill learn faster?

    python -m experiments.catalogue.transfer --skill add_100 --arm prereq --seed 0 --verbose
    python -m experiments.catalogue.transfer --tag c2 --targets add_100,sort_seq --shards 4 --shard 0 --jobs 4

For a target skill and its prerequisites in the pilot's graph
(`cases.CASES`), in the `canonical` form of `run.py`:

    prereq      the prerequisites, mixed, until each passes 95% held-out
                exact (or `--cap` steps); then the target, with 20% of
                each batch kept on the prerequisites (replay)
    scrambled   the prerequisites with every digit of their answers
                passed through a fixed permutation (and yes/no swapped):
                the same text shape with wrong answers, for exactly as
                many steps as the same seed's `prereq` arm needed; then
                the target, with 20% replay of the scrambled records

From scratch is C1's `canonical` arm (`run.py`), with the same model,
data, budget and seeds. One optimiser and one schedule for the whole
run. Steps to 90% on the target are counted over all phases (the
compute view) and over the target phase only (the transfer view).
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.catalogue import cases as P
from experiments.catalogue.mix import MixRun
from experiments.catalogue.run import BUDGET, SKILLS, encode, texts
from experiments.skill_unlock.run import parser

HERE = Path(__file__).resolve().parent
ARMS = ("prereq", "scrambled")
SEEDS = (0, 1, 2)
PERM = str.maketrans("0123456789", "7305918246")


def scramble(output: str) -> str:
    if output in ("yes", "no"):
        return "no" if output == "yes" else "yes"
    return output.translate(PERM)


class TransferRun(MixRun):
    """Task names: a skill, or `scr:<skill>` for its scrambled records."""

    def record(self, name: str, rng: random.Random, split: str):
        if not name.startswith("scr:"):
            return super().record(name, rng, split)
        while True:
            prompt, output = texts(name[4:], "canonical", rng, split)
            ids, lab = encode(prompt, scramble(output), "bytes")
            if len(ids) <= self.a.ctx:
                return ids, lab


def needs(skill: str) -> list[str]:
    return [p for p in P.CASES[skill][2] if p in SKILLS]


def run_one(a) -> dict:
    a.vocab, a.pos = "bytes", "rope"
    run = TransferRun(a)
    pre = needs(a.skill)
    if a.arm == "prereq":
        first = run.phase("prereq", {p: 1.0 for p in pre}, {p: a.drill_threshold for p in pre},
                          a.cap, pre + [a.skill])
        replay = {p: a.replay / len(pre) for p in pre}
    else:
        matched = json.loads(Path(a.matched_from).read_text(encoding="utf-8"))["phases"][0]["steps"]
        first = run.phase("scrambled", {f"scr:{p}": 1.0 for p in pre}, {}, 0, [a.skill], fixed=matched)
        replay = {f"scr:{p}": a.replay / len(pre) for p in pre}
    mix = {a.skill: 1.0 - a.replay, **replay}
    target = run.phase("target", mix, {a.skill: a.threshold}, a.budget - run.step, [a.skill])
    reached = target["end"] if target["passed"] else None
    out = {
        "exp": "c2", "skill": a.skill, "arm": a.arm, "seed": a.seed, "needs": pre,
        "params": sum(p.numel() for p in run.model.parameters()),
        "config": {k: v for k, v in vars(a).items() if k != "out"},
        "seconds": round(time.perf_counter() - run.t0, 1), "steps": run.step,
        "pre_steps": first["steps"], "pre_passed": first["passed"],
        "steps_to": {"0.9": reached},
        "target_steps_to": {"0.9": reached - first["steps"] if reached is not None else None},
        "best": max(r[a.skill] for r in run.curve if a.skill in r),
        "final": run.curve[-1][a.skill], "curve": run.curve, "phases": run.phases,
    }
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("skill", "arm", "seed", "pre_steps", "steps_to",
                                          "target_steps_to", "best", "seconds")}), flush=True)
    return out


def launch(argv: list[str], log: Path, tries: int = 3) -> bool:
    log.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(tries):
        with log.open("a", encoding="utf-8") as f:
            done = subprocess.run([sys.executable, "-m", "experiments.catalogue.transfer", *argv],
                                  stdout=f, stderr=subprocess.STDOUT)
        if done.returncode == 0:
            return True
    return False


def run_parser() -> argparse.ArgumentParser:
    ap = parser()
    ap.add_argument("--skill", choices=SKILLS, required=True)
    ap.add_argument("--matched-from", help="scrambled: the same seed's prereq result")
    ap.add_argument("--gate-n", type=int, default=256)
    ap.set_defaults(arm="prereq", budget=BUDGET, ctx=1024, cap=5000)
    return ap


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="c2")
    ap.add_argument("--targets", required=True,
                    help="comma list of target skills, or `all`: every skill with prerequisites")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    extra = [x for x in a.rest if x != "--"]
    targets = [s for s in SKILLS if P.CASES[s][2]] if a.targets == "all" else a.targets.split(",")
    seeds = [int(s) for s in a.seeds.split(",")]
    pairs = [(t, s) for t in targets for s in seeds]
    mine = pairs[a.shard::a.shards]
    outdir = HERE / "results" / a.tag
    print(f"{a.tag}: shard {a.shard}/{a.shards}: {len(mine)} target-seed pairs, {a.jobs} at a time", flush=True)
    t0 = time.perf_counter()

    def one(pair) -> bool:
        skill, seed = pair
        ok = True
        for arm in ARMS:   # scrambled is matched to prereq, so prereq first
            out = outdir / f"c2_{skill}_{arm}_s{seed}.json"
            if out.exists():
                continue
            argv = ["--skill", skill, "--arm", arm, "--seed", str(seed), "--out", str(out), *extra]
            if arm == "scrambled":
                argv += ["--matched-from", str(outdir / f"c2_{skill}_prereq_s{seed}.json")]
            ok = launch(argv, outdir / "logs" / f"c2_{skill}_{arm}_s{seed}.log") and ok
            print(f"{time.perf_counter() - t0:7.0f}s {out.stem}: {'done' if ok else 'failed'}", flush=True)
            if not ok:
                break
        return ok

    with ThreadPoolExecutor(max(1, a.jobs)) as pool:
        done = list(pool.map(one, mine))
    missing = done.count(False)
    print(f"{a.tag}: shard {a.shard}/{a.shards} ended, {missing} pair(s) failed", flush=True)
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if "--skill" in sys.argv:
        run_one(run_parser().parse_args())
    else:
        main()
