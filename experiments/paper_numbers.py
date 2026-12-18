"""Numbers of PAPER.md that no experiment's summary.md prints, recomputed
from the committed result JSONs.

    python -m experiments.paper_numbers

`skill_unlock/analyze.py` and `catalogue/analyze.py` write every other
table of the paper. This script reads the same JSONs and prints, by
section of the paper:

- §6.1–6.2: the steps each catalogue skill needs alone, their
  distribution and sum, and the share that keeps 90% on longer inputs;
- §6.1: the runs with written steps and with wider generators;
- §6.3: the C2 verdicts of the targets with room to gain, the scrambled
  control alone, and drills first against learning alone;
- §6.4: the skills the uniform mix passes in every seed or never;
- §6.6: the slowest run with a trace, and the 4×4 internalised runs.
"""

from __future__ import annotations

import json
import statistics as st
from collections import Counter
from pathlib import Path

from experiments.catalogue.run import SKILLS

HERE = Path(__file__).resolve().parent
CAT = HERE / "catalogue" / "results"
MUL = HERE / "skill_unlock" / "results"
BUDGET = 10_000


def load(folder: Path, pattern: str = "*.json") -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob(pattern))]


def group(runs: list[dict], *keys: str) -> dict[tuple, list[dict]]:
    out: dict[tuple, list[dict]] = {}
    for r in runs:
        out.setdefault(tuple(r[k] for k in keys), []).append(r)
    return out


def reached(runs: list[dict], key: str = "steps_to") -> list[int]:
    return [r[key]["0.9"] for r in runs if r[key]["0.9"] is not None]


def learned(runs: list[dict]) -> bool:
    """At least 2 of 3 seeds reach 90%, as in catalogue/analyze.py."""
    return len(reached(runs)) >= 2


def median_steps(xs: list[int | None]) -> float | None:
    """catalogue/analyze.py's rule: a seed that never got there counts at
    the budget; None when fewer than 2 seeds got there."""
    got = [x for x in xs if x is not None]
    if len(got) < 2 and len(got) < len(xs):
        return None
    return st.median(x if x is not None else BUDGET for x in xs)


def c1_alone(c1: dict) -> dict[str, float]:
    print("## C1: each skill alone, one English prompt")
    alone = {s: st.median(reached(c1[(s, "canonical")])) for s in SKILLS if learned(c1[(s, "canonical")])}
    for arm in ("canonical", "lsb", "surface"):
        print(f"learned, {arm}: {sum(learned(c1[(s, arm)]) for s in SKILLS)}")
    edges = (250, 500, 1000, 2500, BUDGET)
    bins, low = [], 0
    for high in edges:
        bins.append(sum(low < m <= high for m in alone.values()))
        low = high
    slowest = max(alone, key=alone.get)
    print(f"median steps {st.median(alone.values()):.0f}; at most 1,000: {sum(m <= 1000 for m in alone.values())}; "
          f"by bin {dict(zip(edges, bins))}; slowest {slowest} {alone[slowest]:.0f}; sum {sum(alone.values()):.0f}")
    longer = {s: st.mean(r["longer"] for r in c1[(s, "canonical")]) for s in alone}
    print(f"longer inputs (mean over seeds): at least 90% {sum(v >= 0.9 for v in longer.values())}, "
          f"below 10% {sum(v < 0.1 for v in longer.values())}, of {len(longer)}")
    for s in ("continue_count", "add_column", "sub_column", "mul_large_scratch"):
        print(f"{s}: best per seed, one prompt {[round(r['best'], 3) for r in c1[(s, 'canonical')]]}, "
              f"surface {[round(r['best'], 3) for r in c1[(s, 'surface')]]}")
    both = [s for s in alone if learned(c1[(s, "surface")])]
    ratio = st.median(st.median(reached(c1[(s, "surface")])) / alone[s] for s in both)
    print(f"surface against one prompt, on the {len(both)} skills both learn: median ratio {ratio:.2f}")
    print()
    return alone


def written_steps(c1: dict) -> None:
    print("## Written steps and wider generators")
    for tag in ("c1fix", "c1trace", "c1trace2", "c1wide", "c1wide2"):
        runs = group(load(CAT / tag), "skill", "arm")
        print(f"### {tag}: {sum(len(v) for v in runs.values())} runs")
        for (skill, arm), rs in sorted(runs.items()):
            got = reached(rs)
            steps = f"median {st.median(got):.0f}" if len(got) == len(rs) else f"{len(got)}/{len(rs)} seeds"
            one_pass = c1[(skill, "canonical")]
            print(f"{skill:18} {arm:13} {steps:12} best {min(r['best'] for r in rs):.3f}–{max(r['best'] for r in rs):.3f} "
                  f"longer {st.mean(r['longer'] for r in rs):.0%} | one pass {len(reached(one_pass))}/3, "
                  f"best {max(r['best'] for r in one_pass):.0%}")
    print()


def c2(c1: dict) -> None:
    print("## C2: prerequisites first")
    runs = group(load(CAT / "c2"), "skill", "arm")
    rows = []
    for (skill, arm), pre in sorted(runs.items()):
        if arm != "prereq":
            continue
        scr = runs[(skill, "scrambled")]
        rows.append({"skill": skill, "edges": len(pre[0]["needs"]),
                     "alone": median_steps([r["steps_to"]["0.9"] for r in c1[(skill, "canonical")]]),
                     "all": median_steps([r["steps_to"]["0.9"] for r in pre]),
                     "target": median_steps([r["target_steps_to"]["0.9"] for r in pre]),
                     "scrambled": median_steps([r["target_steps_to"]["0.9"] for r in scr])})
    for r in rows:
        a, p, x = r["alone"], r["target"], r["scrambled"]
        r["verdict"] = ("neither" if a is None else "hurts") if p is None else "only with" if a is None else (
            "helps" if p <= 0.8 * a and (x is None or p < x) else "hurts" if p >= 1.25 * a else "neutral")
    room = [r for r in rows if r["alone"] is None or r["alone"] >= 1000]
    print(f"targets {len(rows)}, edges {sum(r['edges'] for r in rows)}, with room to gain {len(room)}")
    print("verdicts, with room:", dict(Counter(r["verdict"] for r in room)))
    print("verdicts, all:", dict(Counter(r["verdict"] for r in rows)))
    print("helps, with room:", [r["skill"] for r in room if r["verdict"] == "helps"])
    cut = [r["skill"] for r in room if r["alone"] and r["scrambled"] and r["scrambled"] <= 0.8 * r["alone"]]
    print(f"scrambled drills alone cut the target phase to 0.8 of alone or less: {len(cut)} {cut}")
    print("drills first, all steps, fewer than alone:",
          [(r["skill"], r["all"], r["alone"]) for r in rows if r["all"] and (r["alone"] is None or r["all"] < r["alone"])])
    for arm in ("prereq", "scrambled"):
        print(f"ring_direct, {arm}: steps to 90% per seed {[r['steps_to']['0.9'] for r in runs[('ring_direct', arm)]]}")
    print(f"ring_direct, alone: {[r['steps_to']['0.9'] for r in c1[('ring_direct', 'canonical')]]}")
    print()


def c3(alone: dict[str, float]) -> None:
    print("## C3: one model for all skills")
    runs = group(load(CAT / "c3"), "model", "schedule")
    uniform = runs[("L4d128", "uniform")]
    every = [s for s in SKILLS if all(r["final"][s] >= 0.9 for r in uniform)]
    never = sorted((alone[s], s) for s in alone if all(r["final"][s] < 0.9 for r in uniform))
    print(f"uniform L4d128 passes in every seed: {len(every)}, the slowest of them alone "
          f"{max(alone[s] for s in every if s in alone):.0f} steps")
    print(f"learned alone, never passed by the uniform mix: {len(never)} {never}")
    params = {m: rs[0]["params"] for (m, s), rs in runs.items() if s == "uniform"}
    print(f"parameters {params}; steps per skill in 40,000: {40_000 / len(SKILLS):.0f}")
    print()


def boundary() -> None:
    print("## Boundary map")
    runs = load(MUL / "boundary")
    trace = [r["steps_to"]["trace"]["0.9"] for r in runs if r["arm"] == "trace"]
    print(f"runs {len(runs)}; with a trace: {len(trace)}, slowest {max(trace)} steps")
    best = {arm: [max(c.get("direct", 0) for c in r["curve"]) for r in runs if r["arm"] == arm and r["n"] == 4]
            for arm in ("direct", "internalize")}
    print(f"4x4, mean best over 18 runs: internalised {st.mean(best['internalize']):.1%}, direct {st.mean(best['direct']):.1%}")


def main() -> None:
    c1 = group(load(CAT / "c1", "c1_*.json"), "skill", "arm")
    alone = c1_alone(c1)
    written_steps(c1)
    c2(c1)
    c3(alone)
    boundary()


if __name__ == "__main__":
    main()
