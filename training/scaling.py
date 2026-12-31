"""How long to train, and at what size: the evidence of finished runs, and fitted curves.

    python -m training.scaling gains                  # each recipe's final answers against its constant phase
    python -m training.scaling curve <run> [<run>...]  # one run's eval rows: the constant phase of a trunk
    python -m training.scaling fit 10=81.0 20=84.2 40=86.0 [--gain 31]   # score against budget, the knee

`gains` reads every finished run of training/runs/ and groups the seeds of each recipe
(the run id without its seed). For each it prints the final valid answers, the answers
at the end of the constant learning rate (the last evaluation before the decay, at
`1 - decay` of the steps) and the difference: what the decay adds. Runs of one recipe at
several budgets that share their constant phase show how a single constant-rate run
(a trunk) with a short decay from each of its checkpoints gives every budget's final
score (docs/proposals/scaling.md).

`fit` fits score(E) = top - b * E**-beta to budgets E (epochs, steps or minutes) and
their scores, by least squares over a grid of beta, and prints what each doubling of
the budget is predicted to add. With `--gain g` it names the knee: the smallest budget
from which one more doubling adds less than g.

Standard library only: it reads the runs' JSON and fits three numbers.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from training.common import RUNS

SEED = re.compile(r"_s\d+$")


def eval_rows(folder: Path) -> list[dict]:
    """The main phase's evaluations of a run, in order (the chat phase is not among them)."""
    path = folder / "metrics.jsonl"
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as lines:     # a run with skills logs hundreds of MB
        for line in lines:
            if line.startswith('{"kind": "eval"'):
                row = json.loads(line)
                if "valid/mean" in row:
                    rows.append(row)
    return rows


def score(row: dict, split: str = "valid") -> float:
    """Exact answers of a split, in percent."""
    return 100 * row[f"{split}/mean"]["accuracy"]


def decay_start(info: dict) -> int:
    """The step at which a finished run's learning rate starts to fall."""
    t = info["config"]["train"]
    return int(info["steps"] * (1 - t.get("decay", 0.2)))


def held(rows: list[dict], step: int, slack: float = 0.005) -> dict | None:
    """The last evaluation at or before `step`: the constant phase's end, for a decay start.
    An evaluation up to `slack` of the steps after it still counts: the decay starts at a
    rounded share of the steps, the evaluation at the end of an epoch."""
    before = [r for r in rows if 0 < r["step"] <= step * (1 + slack)]
    return before[-1] if before else None


def finished(root: Path = RUNS) -> list[tuple[dict, list[dict]]]:
    """Every finished run with its evaluations, the smoke runs left out."""
    out = []
    for path in sorted(root.glob("*/run.json")):
        info = json.loads(path.read_text(encoding="utf-8"))
        if info.get("status") != "done" or info.get("smoke") or "plateau" in info.get("config", {}).get("train", {}):
            continue
        rows = eval_rows(path.parent)
        if len(rows) >= 2:
            out.append((info, rows))
    return out


def gains(root: Path = RUNS, split: str = "valid", pattern: str = "") -> list[dict]:
    """Per recipe (run id without the seed): its final score, the score at the end of its
    constant phase and the difference, with the seeds' spread."""
    groups = defaultdict(list)
    for info, rows in finished(root):
        if pattern and not re.search(pattern, info["id"]):
            continue
        groups[SEED.sub("", info["id"])].append((info, rows))
    out = []
    for name, runs in sorted(groups.items()):
        finals, helds, at = [], [], []
        for info, rows in runs:
            h = held(rows, decay_start(info))
            if h is None or h is rows[-1]:
                continue
            finals.append(score(rows[-1], split))
            helds.append(score(h, split))
            at.append(h["epoch"])
        if not finals:
            continue
        info = runs[0][0]
        out.append({
            "recipe": name, "seeds": len(finals), "parameters": info["parameters"]["total"],
            "dataset": info["dataset"]["version"], "epochs": info["config"]["train"]["epochs"],
            "steps": info["steps"], "minutes": statistics.mean(i["train_seconds"] / 60 for i, _ in runs
                                                                 if i.get("train_seconds")),
            "final": statistics.mean(finals), "spread": statistics.pstdev(finals) if len(finals) > 1 else None,
            "held_epoch": statistics.mean(at), "held": statistics.mean(helds),
            "gain": statistics.mean(f - h for f, h in zip(finals, helds))})
    return out


def fit(points: list[tuple[float, float]], betas=None) -> dict:
    """score(E) = top - b * E**-beta, least squares in (top, b) for each beta of a grid."""
    if len(points) < 3:
        raise ValueError("a curve of three numbers needs at least three points")
    betas = betas or [i / 100 for i in range(5, 301)]
    best = None
    for beta in betas:
        xs = [e ** -beta for e, _ in points]
        ys = [s for _, s in points]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx == 0:
            continue
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        top, b = my - slope * mx, -slope
        error = sum((top - b * x - y) ** 2 for x, y in zip(xs, ys))
        if b > 0 and (best is None or error < best["sse"]):
            best = {"top": top, "b": b, "beta": beta, "sse": error}
    if best is None:
        raise ValueError("the scores do not rise with the budget")
    best["rmse"] = math.sqrt(best["sse"] / len(points))
    return best


def answers(run: str, root: Path = RUNS) -> tuple[str, list[dict]]:
    """A finished run's dataset version and its valid answers, those it was not told."""
    info = json.loads((root / run / "run.json").read_text(encoding="utf-8"))
    version = info["dataset"]["version"]
    path = root / run / "eval" / f"d{version}" / "answers.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        rows = [r for r in map(json.loads, lines) if r["split"] == "valid" and not r["told"]]
    return version, rows


def fixed(before: list[str], after: list[str], root: Path = RUNS, records=None) -> dict:
    """Exact answers of two groups of runs, each a recipe's seeds on one release, on the valid
    records whose text both releases share: what did not change, learnt as well as before?
    By type and overall, the mean over each group's seeds."""
    from training import common
    records = records or common.records
    groups = [[answers(run, root) for run in runs] for runs in (before, after)]
    versions = [{v for v, _ in g} for g in groups]
    if any(len(v) != 1 for v in versions):
        raise ValueError(f"each group must hold runs of one release: {versions}")
    (old,), (new,) = versions
    langs = sorted({r["lang"] for g in groups for _, rows in g for r in rows})
    texts = {(v, lang): records(lang, "valid", v) for v in (old, new) for lang in langs}
    same = {lang: set(texts[(old, lang)]) & set(texts[(new, lang)]) for lang in langs}
    out = {}
    for name, group in zip(("before", "after"), groups):
        per_seed = []
        for version, rows in group:
            right = defaultdict(lambda: [0, 0])
            for r in rows:
                if texts[(version, r["lang"])][r["record"]] not in same[r["lang"]]:
                    continue
                for key in ("all", r["type"], f"lang:{r['lang']}"):
                    right[key][0] += r["gold"] == r["predicted"]
                    right[key][1] += 1
            per_seed.append(right)
        keys = set.intersection(*(set(s) for s in per_seed))
        out[name] = {k: {"answers": per_seed[0][k][1],
                         "right": statistics.mean(100 * s[k][0] / s[k][1] for s in per_seed),
                         "spread": statistics.pstdev([100 * s[k][0] / s[k][1] for s in per_seed])
                         if len(per_seed) > 1 else None}
                     for k in keys}
    out["versions"] = (old, new)
    return out


def predict(curve: dict, budget: float) -> float:
    return curve["top"] - curve["b"] * budget ** -curve["beta"]


def knee(curve: dict, gain: float, start: float, stop: float = 1e6) -> float | None:
    """The smallest budget, on a doubling ladder from `start`, from which one more doubling
    is predicted to add less than `gain`."""
    e = start
    while e <= stop:
        if predict(curve, 2 * e) - predict(curve, e) < gain:
            return e
        e *= 2
    return None


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    g = sub.add_parser("gains", help="final answers against the constant phase, per recipe")
    g.add_argument("--split", default="valid", choices=("valid", "probe"))
    g.add_argument("--match", default="", help="a regular expression the run ids must match")
    c = sub.add_parser("curve", help="the eval rows of runs")
    c.add_argument("runs", nargs="+")
    c.add_argument("--split", default="valid", choices=("valid", "probe"))
    f = sub.add_parser("fit", help="score against budget: the curve and its knee")
    f.add_argument("points", nargs="+", help="budget=score, e.g. 10=81.0")
    f.add_argument("--gain", type=float, help="the least gain a doubling must bring")
    x = sub.add_parser("fixed", help="two releases on the valid records they share: the release check")
    x.add_argument("before", help="the runs on the old release, comma-separated (one recipe's seeds)")
    x.add_argument("after", help="the runs on the new release, comma-separated")
    x.add_argument("--least", type=int, default=300, help="types with fewer answers are not listed")
    a = ap.parse_args()
    if a.command == "fixed":
        found = fixed(a.before.split(","), a.after.split(","))
        old, new = found["versions"]
        print(f"valid records with the same text in {old} and {new}: exact answers, mean of the seeds")
        rows = sorted(set(found["before"]) & set(found["after"]),
                      key=lambda k: (k != "all", not k.startswith("lang:"), -found["before"][k]["answers"]))
        for k in rows:
            b, n = found["before"][k], found["after"][k]
            if k != "all" and b["answers"] < a.least:
                continue
            sd = "/".join(f"{s['spread']:.2f}" if s["spread"] is not None else "-" for s in (b, n))
            print(f"  {k:28s} {b['answers']:6d}  {b['right']:6.2f} -> {n['right']:6.2f}  "
                  f"({n['right'] - b['right']:+.2f}, sd {sd})")
        return
    if a.command == "gains":
        print(f"{'recipe':64s} {'params':>6s} {'ep':>3s} {'steps':>6s} {'min':>4s} {'final':>6s} "
              f"{'sd':>4s} {'held at':>7s} {'held':>6s} {'gain':>5s}")
        for r in gains(split=a.split, pattern=a.match):
            sd = f"{r['spread']:.2f}" if r["spread"] is not None else "-"
            print(f"{r['recipe'][:64]:64s} {r['parameters'] / 1e6:6.1f} {r['epochs']:3d} {r['steps']:6d} "
                  f"{r['minutes']:4.0f} {r['final']:6.2f} {sd:>4s} {r['held_epoch']:7.1f} {r['held']:6.2f} "
                  f"{r['gain']:+5.2f}  n={r['seeds']}")
    elif a.command == "curve":
        for run in a.runs:
            rows = eval_rows(RUNS / run)
            print(run)
            print("  " + "  ".join(f"e{r['epoch']:g}:{score(r, a.split):.1f}" for r in rows if r["step"]))
    else:
        points = [tuple(float(x) for x in p.split("=")) for p in a.points]
        curve = fit(points)
        print(f"score(E) = {curve['top']:.2f} - {curve['b']:.2f} * E^-{curve['beta']:.2f}  "
              f"(rmse {curve['rmse']:.2f} on {len(points)} points)")
        e = min(p[0] for p in points)
        for _ in range(6):
            print(f"  {e:g} -> {2 * e:g}: {predict(curve, e):.2f} -> {predict(curve, 2 * e):.2f} "
                  f"({predict(curve, 2 * e) - predict(curve, e):+.2f})")
            e *= 2
        if a.gain is not None:
            k = knee(curve, a.gain, min(p[0] for p in points))
            print(f"knee at {k:g}: one more doubling adds less than {a.gain:g}" if k else "no knee in range")


if __name__ == "__main__":
    main()
