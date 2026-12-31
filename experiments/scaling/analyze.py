"""Round 1 of the scaling study (docs/proposals/scaling.md §5): the rules R1-R4 and the
method check, computed from the runs of training/cloud-scaling.yml in training/runs/ and
the paired timing in training/timing/results/timing.json.

    python -m experiments.scaling.analyze            # prints the tables; writes results.md beside it

Every number of the round's report comes from here (rule 12 of experiments/README.md).
"""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from training.common import HERE, RUNS
from training.scaling import eval_rows, score

OUT = Path(__file__).with_name("results.md")
TIMING = HERE / "timing" / "results" / "timing.json"
ARM = re.compile(r"_(?:qwen3-)?(?P<size>[sml])-c-(?P<name>scale(?:-wd3|-pool4)?|e10)-.*?vg2(?:-(?P<tag>e10|e20|e40|p40))?"
                 r"_d(?P<version>[\d.]+)_s(?P<seed>\d+)$")
G = 0.015              # R1's least gain a doubling must bring, a share of the checks
FLOOR = 0.010          # σ is never below this share of the checks
SIZE = {"s": "S", "m": "M", "l": "L"}


def arms(root: Path = RUNS) -> dict:
    """Each arm's runs: (size, variant, release epochs) -> [run facts]."""
    found = defaultdict(list)
    for path in sorted(root.glob("*/run.json")):
        m = ARM.search(path.parent.name)
        if not m:
            continue
        info = json.loads(path.read_text(encoding="utf-8"))
        if info.get("status") != "done" or "bench_chat" not in info.get("result", {}):
            continue
        variant = {"scale": "release", "scale-wd3": "wd 0.3", "scale-pool4": "fresh pool", "e10": "recipe"}[m["name"]]
        epochs = 40 if m["tag"] == "p40" else int((m["tag"] or "e10")[1:])
        rows = eval_rows(path.parent)
        bench = info["result"]["bench_chat"]
        found[(m["size"], variant, epochs)].append({
            "id": path.parent.name, "seed": int(m["seed"]), "passed": bench["passed"], "total": bench["total"],
            "valid": score(rows[-1]) if rows else None, "chat_valid": 100 * info["result"]["chat"]["valid"]["accuracy"],
            "steps": info["steps"], "chat_steps": info.get("chat_steps", 0), "minutes": info["train_seconds"] / 60,
            "gpu": info["environment"].get("gpu"), "info": info})
    return found


def sigma(found: dict) -> tuple[float, int]:
    """The bench's pooled sd between seeds of one arm, in checks, and its degrees of freedom."""
    num = df = 0
    for runs in found.values():
        if len(runs) > 1:
            num += (len(runs) - 1) * statistics.variance([r["passed"] for r in runs])
            df += len(runs) - 1
    total = next(iter(found.values()))[0]["total"]
    return max(math.sqrt(num / df) if df else 0.0, FLOOR * total), df


def mean(runs: list[dict], key: str = "passed") -> float:
    return statistics.mean(r[key] for r in runs)


def compare(a: list[dict], b: list[dict], s: float) -> dict:
    """b against a: the gain, its SE and whether it is real (at least 2 SE)."""
    gain = mean(b) - mean(a)
    se = s * math.sqrt(1 / len(a) + 1 / len(b))
    return {"gain": gain, "se": se, "real": gain >= 2 * se}


def speeds() -> dict:
    """Steps a second at batch 32 of each size on the timing machine."""
    if not TIMING.exists():
        return {}
    rows = json.loads(TIMING.read_text(encoding="utf-8"))["rows"]
    return {re.search(r"(?:qwen3-|/)([sml])-c-", r["config"])[1]: r["steps_per_second"]
            for r in rows if r.get("batch") == 32 and "steps_per_second" in r}


def method_check(found: dict) -> list[str]:
    """The recipe's seed 0 and the periodic S at 10 epochs, seed 0, must read the same data."""
    recipe = [r for r in found.get(("s", "recipe", 10), []) if r["seed"] == 0]
    periodic = [r for r in found.get(("s", "release", 10), []) if r["seed"] == 0]
    if not recipe or not periodic:
        return ["method check: a run is missing"]
    a, b = recipe[0]["info"], periodic[0]["info"]
    out = []
    for key in ("access_rotation", "books", "contrast", "train_records", "train_tokens"):
        x, y = a["dataset"].get(key), b["dataset"].get(key)
        if key == "contrast" and x and y:
            x = [w.get("sha256") for w in x.get("windows", [])]
            y = [w.get("sha256") for w in y.get("windows", [])]
        out.append(f"{key}: {'same' if x == y else 'DIFFERENT'}")
    out.append(f"steps {a['steps']} / {b['steps']}, chat steps {a.get('chat_steps')} / {b.get('chat_steps')}")
    return out


def report(found: dict) -> str:
    s, df = sigma(found)
    total = next(iter(found.values()))[0]["total"]
    lines = ["# Scaling study, round 1: results", "",
             f"Bench v6.0.0 in the chat template, {total} checks. σ = {s:.1f} checks "
             f"({100 * s / total:.2f}%), pooled over {df} degrees of freedom (floor {100 * FLOOR:.1f}%).", "",
             "| size | arm | epochs | seeds | bench | sd | valid before chat | chat valid | steps | train min |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (size, variant, epochs), runs in sorted(found.items(), key=lambda kv: ("sml".index(kv[0][0]), kv[0][1], kv[0][2])):
        sd = statistics.stdev([r["passed"] for r in runs]) if len(runs) > 1 else float("nan")
        lines.append(f"| {SIZE[size]} | {variant} | {epochs} | {len(runs)} | {mean(runs):.1f} | {sd:.1f} | "
                     f"{mean(runs, 'valid'):.2f} | {mean(runs, 'chat_valid'):.2f} | {mean(runs, 'steps'):.0f} | "
                     f"{mean(runs, 'minutes'):.0f} |")
    lines += ["", "## R1: the budget of a size", "",
              f"A doubling is worth its time when it gains at least {100 * G:.1f}% of the checks "
              f"({G * total:.0f}) and at least 2 SE.", "",
              "| size | doubling | gain | SE | needed | verdict |", "|---|---|---:|---:|---:|---|"]
    for size in "sml":
        for lo, hi in ((10, 20), (20, 40)):
            a, b = found.get((size, "release", lo)), found.get((size, "release", hi))
            if not a or not b:
                continue
            c = compare(a, b, s)
            need = max(G * total, 2 * c["se"])
            lines.append(f"| {SIZE[size]} | {lo} → {hi} | {c['gain']:+.1f} | {c['se']:.1f} | {need:.1f} | "
                         f"{'worth it' if c['gain'] >= need else 'not worth it'} |")
    pace = speeds()
    if pace:
        lines += ["", "## R2: the bench against minutes on one machine", "",
                  "Minutes are the runs' steps (main and chat phase) at the timing machine's steps a second, batch 32.",
                  "", "| size | epochs | minutes | bench |", "|---|---:|---:|---:|"]
        points = []
        for (size, variant, epochs), runs in found.items():
            if variant == "release" and size in pace:
                minutes = (mean(runs, "steps") + mean(runs, "chat_steps")) / pace[size] / 60
                points.append((minutes, size, epochs, mean(runs)))
        for minutes, size, epochs, bench in sorted(points):
            lines.append(f"| {SIZE[size]} | {epochs} | {minutes:.0f} | {bench:.1f} |")
    lines += ["", "## R3: fresh stories", ""]
    pool, e20, e40 = (found.get(("s", v, e)) for v, e in (("fresh pool", 40), ("release", 20), ("release", 40)))
    if pool and e20 and e40:
        x0, x1, x = math.log(mean(e20, "steps")), math.log(mean(e40, "steps")), math.log(mean(pool, "steps"))
        at = mean(e20) + (mean(e40) - mean(e20)) * (x - x0) / (x1 - x0)
        gain, se = mean(pool) - at, s * math.sqrt(1 / len(pool) + 1 / len(e40))
        dv = mean(pool, "valid") - mean(e40, "valid")
        lines.append(f"The pool arm at {mean(pool, 'steps'):.0f} steps: {mean(pool):.1f} against {at:.1f} for the "
                     f"release at those steps: {gain:+.1f} (SE {se:.1f}); valid {dv:+.2f} against 40 epochs. "
                     f"{'Draw fresh' if gain >= 2 * se and dv >= -0.5 else 'Read the release again'}.")
    lines += ["", "## R4: weight decay 0.3 at 40 epochs", ""]
    wd = found.get(("s", "wd 0.3", 40))
    if wd and e40:
        c = compare(e40, wd, s)
        lines.append(f"{mean(wd):.1f} against {mean(e40):.1f}: {c['gain']:+.1f} (SE {c['se']:.1f}). "
                     f"{'Use 0.3 at 40 epochs; check 10 and 20 next' if c['real'] else 'Keep 0.1'}.")
    lines += ["", "## Method check", "", *[f"- {line}" for line in method_check(found)], ""]
    return "\n".join(lines)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    found = arms()
    if not found:
        raise SystemExit("no runs of the round in training/runs/")
    text = report(found)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
