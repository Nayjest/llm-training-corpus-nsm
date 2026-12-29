"""The tables of the README from results/.

    python -m experiments.text_thinking.report
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = (0, 1, 2)
ARMS = ("base", "direct", "think", "adaptive")


def _load(name: str):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _ms(values) -> str:
    if not values:
        return "–"
    m = statistics.mean(values)
    if len(values) == 1:
        return f"{100 * m:.1f}"
    return f"{100 * m:.1f} ± {100 * statistics.stdev(values):.1f}"


def step1() -> str:
    by = defaultdict(list)                     # (family, steps) -> accuracy per seed
    counts = defaultdict(int)
    for s in SEEDS:
        d = _load(f"base_s{s}.json")
        if not d:
            continue
        cell = defaultdict(lambda: [0, 0])
        for r in d["rows"]:
            if r["family"] == "mind" and r["kind"] != "moved":
                continue
            n = min(r["steps"], 3)
            for key in ((r["family"], n), ("all", n)):
                cell[key][0] += r["right"]
                cell[key][1] += 1
        for key, (a, b) in cell.items():
            by[key].append(a / b)
            counts[key] = b
    fams = ("relation", "logic", "people", "mind", "all")
    out = ["| family | 1 step | 2 steps | 3+ steps |", "|---|---:|---:|---:|"]
    for f in fams:
        cells = [f"{_ms(by[(f, n)])} ({counts[(f, n)]})" if by[(f, n)] else "–" for n in (1, 2, 3)]
        out.append(f"| {f} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def _acc(rows, part, lo, hi=99, lang=None, family=None):
    got = [r for r in rows if r["set"] == part and lo <= r["steps"] <= hi
           and (lang is None or r["lang"] == lang) and (family is None or r["family"] == family)]
    return (sum(r["right"] for r in got) / len(got), len(got),
            sum(r["thought"] for r in got) / len(got), statistics.mean(r["chars"] for r in got)) if got else None


def step2() -> str:
    rows = {}
    for arm in ARMS:
        for s in SEEDS:
            e, b, t = _load(f"eval_{arm}_s{s}.json"), _load(f"bench_{arm}_s{s}.json"), _load(f"train_{arm}_s{s}.json")
            if e:
                rows[arm, s] = (e, b, t)
    head = ["| arm | novel, 2+ steps (P) | novel, 1 step | seen, 2+ steps | seen, 1 step | thinks, novel 2+ / 1 | bench of 977 | train s (mixed GPUs) | family tokens |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        got = [rows[arm, s] for s in SEEDS if (arm, s) in rows]
        if not got:
            continue
        def col(part, lo, hi=99, k=0):
            return [_acc(e["rows"], part, lo, hi)[k] for e, _, _ in got]
        thinks = (f"{statistics.mean(col('novel', 2, k=2)):.2f} / {statistics.mean(col('novel', 1, 1, k=2)):.2f}")
        bench = [b["totals"]["all"]["passed"] for _, b, _ in got if b]
        bench_s = f"{statistics.mean(bench):.1f} ± {statistics.stdev(bench):.1f}" if len(bench) > 1 else str(bench)
        secs = [t["seconds"] for _, _, t in got if t]
        toks = [t["family_pool_tokens"] for _, _, t in got if t]
        head.append(f"| {arm} | {_ms(col('novel', 2))} | {_ms(col('novel', 1, 1))} | {_ms(col('seen', 2))} | "
                    f"{_ms(col('seen', 1, 1))} | {thinks} | {bench_s} | "
                    f"{statistics.mean(secs):.0f} | {toks[0] if toks else '–'} |" if secs else
                    f"| {arm} | {_ms(col('novel', 2))} | {_ms(col('novel', 1, 1))} | {_ms(col('seen', 2))} | "
                    f"{_ms(col('seen', 1, 1))} | {thinks} | {bench_s} | – | – |")
    fam = ["", "Novel wordings, 2+ steps, by family (mean of seeds):", "",
           "| arm | relation | logic | people | mind | en | uk |", "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        got = [rows[arm, s][0] for s in SEEDS if (arm, s) in rows]
        if not got:
            continue
        cells = []
        for f in ("relation", "logic", "people", "mind"):
            cells.append(_ms([_acc(e["rows"], "novel", 2, family=f)[0] for e in got if _acc(e["rows"], "novel", 2, family=f)]))
        for lang in ("en", "uk"):
            cells.append(_ms([_acc(e["rows"], "novel", 2, lang=lang)[0] for e in got]))
        fam.append(f"| {arm} | " + " | ".join(cells) + " |")
    return "\n".join(head + fam)


def main() -> None:
    print("## Step 1\n")
    print(step1())
    print("\n## Step 2\n")
    print(step2())


if __name__ == "__main__":
    main()
