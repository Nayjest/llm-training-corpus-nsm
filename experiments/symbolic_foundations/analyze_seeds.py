"""Paired S-vs-L comparison across seeds for the contested subset.

    python -m experiments.symbolic_foundations.analyze_seeds

Reads the standard-budget screen (learnable.json, seed 0),
learnable_seed1.json, learnable_seed2.json (when present) and the
extended-budget L runs (learnable_Llong.json). Writes
results/seeds_summary.md: per-case mean±sd of best content accuracy
by size across seeds, paired Δ(L−S) per seed, verdict stability,
and the extended-budget L verdict next to the standard one. This is
the analysis REPORT §13's size paragraph promised: at fixed steps
the larger model was undertrained and single-seed deltas are noise;
here size is compared at equal steps across seeds, and separately
at extended steps for L.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = {0: "learnable.json", 1: "learnable_seed1.json", 2: "learnable_seed2.json"}


def load(name):
    p = HERE / "results" / name
    if not p.exists():
        return {}
    return {(r["case"], r["size"]): r
            for r in json.loads(p.read_text(encoding="utf-8"))["runs"]}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    by_seed = {seed: load(name) for seed, name in FILES.items()}
    llong = load("learnable_Llong.json")
    cases = sorted({c for runs in by_seed.values() for c, _s in runs})
    lines = ["# Size comparison across seeds (contested subset)", "",
             "Best held-out content accuracy, mean±sd across seeds present; "
             "paired Δ per seed in parentheses. Lext = L at extended "
             "budget (810 repetitions, seed 0).", "",
             "| case | S mean±sd | L mean±sd | paired Δ (per seed) | Lext (810 reps) |",
             "|---|---:|---:|---|---:|"]
    deltas = []
    for case in cases:
        row = {}
        for size in ("S", "L"):
            vals = [by_seed[s][(case, size)]["best_test_content"]
                    for s in by_seed if (case, size) in by_seed[s]]
            row[size] = vals
        paired = [round(by_seed[s][(case, "L")]["best_test_content"]
                         - by_seed[s][(case, "S")]["best_test_content"], 2)
                  for s in sorted(by_seed)
                  if (case, "S") in by_seed[s] and (case, "L") in by_seed[s]]
        deltas += paired
        ext = llong.get((case, "L"))
        lines.append(
            f"| `{case}` | "
            f"{statistics.mean(row['S']):.2f}±{(statistics.pstdev(row['S']) if len(row['S'])>1 else 0):.2f} | "
            f"{statistics.mean(row['L']):.2f}±{(statistics.pstdev(row['L']) if len(row['L'])>1 else 0):.2f} | "
            f"{', '.join(f'{d:+.2f}' for d in paired)} | "
            f"{(f"{ext['best_test_content']:.2f} {ext['verdict']}" if ext else '—')} |")
    if deltas:
        lines += ["", f"Paired Δ(L−S) over {len(deltas)} case-seeds: "
                  f"mean {statistics.mean(deltas):+.3f}, "
                  f"median {statistics.median(deltas):+.3f}, "
                  f"L ahead {sum(d > 0.05 for d in deltas)}, "
                  f"S ahead {sum(d < -0.05 for d in deltas)}, "
                  f"within ±0.05: {sum(abs(d) <= 0.05 for d in deltas)}.", ""]
    out = HERE / "results" / "seeds_summary.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"-> {out} ({len(cases)} cases)")


if __name__ == "__main__":
    main()
