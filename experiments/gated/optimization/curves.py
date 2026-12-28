"""Read the archived fast study. All times are observed cumulative update seconds."""

import argparse
import json
import math
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[2] / "fast_study" / "results"
ARMS = ("q", "packed", "value1", "value_depth", "value_decay", "value_gated")


@dataclass(frozen=True)
class Point:
    stage: str
    probe: float
    seconds: float | None


def first_hit(points, threshold):
    """Stop at the first qualifying observation even when its timing is unavailable."""
    return next((p for p in points if p.probe >= threshold), None)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def value_curve(row, root):
    """Match the ten saved scores to the run's actual epoch boundaries and chat tail."""
    arm, size, seed = row["arm"], row["size"], row["seed"]
    values = row["values"]
    path = root / f"{arm}-{size}{seed}" / "metrics.json"
    probes = row["probe"]
    if len(probes) != 10 or not math.isclose(probes[-1], values["probe"]):
        raise ValueError(f"Inconsistent summary for {path}")
    # A summary on its own times only the two endpoints.
    seconds = [None] * 9 + [values["text_seconds"]]
    if path.exists():
        data = read(path)
        if (not data["complete"] or data["data"]["version"] != "0.23.0"
                or (data["source"], data["size"], data["seed"]) != (row["source"], size, seed)):
            raise ValueError(f"Unmatched run in {path}")
        model = data["models"][arm]
        by_step = {}
        elapsed = last = 0
        for w in model["windows"]:
            if w["step"] <= last or not 0 < w["seconds"] < math.inf:
                raise ValueError(f"Invalid training window in {path}")
            last = w["step"]
            elapsed += w["seconds"]
            by_step[last] = elapsed
        ends = list(accumulate(e["steps"] for e in data["packed"]))
        if (len(ends) != 10 or last != ends[-1] or not all(end in by_step for end in ends)
                or not math.isclose(elapsed, values["text_seconds"])
                or not math.isclose(elapsed + model["chat_seconds"], values["seconds"])
                or not math.isclose(100 * model["before_chat"]["probe/mean"]["accuracy"], row["before_chat"])):
            raise ValueError(f"Inconsistent timing or endpoint in {path}")
        for i, (score, expected) in enumerate(zip(model["scores"], probes, strict=True), 1):
            if score["epoch"] != i or not math.isclose(100 * score["probe/mean"]["accuracy"], expected):
                raise ValueError(f"Inconsistent epoch {i} in {path}")
        seconds = [by_step[end] for end in ends]
    points = [Point(str(i + 1), probes[i], seconds[i]) for i in range(9)]
    points.append(Point("10t", row["before_chat"], seconds[-1]))
    points.append(Point("10c", probes[-1], values["seconds"]))
    return points


def curves(root=RESULTS):
    result = {}
    for size, summary in read(root / "summary.json")["full"].items():
        for run in summary["runs"]:
            for arm, curve in run["curves"].items():
                result[size, arm, run["seed"]] = [
                    Point(str(i) if i < 10 else "10c", p["probe"], p.get("seconds"))
                    for i, p in enumerate(curve, 1)
                ]
    for row in read(root / "value_summary.json"):
        key = row["size"], row["arm"], row["seed"]
        if key in result:
            raise ValueError(f"Duplicate curve {key}")
        result[key] = value_curve(row, root)
    return result


def report(data, thresholds=(60, 70)):
    stages = [str(i) for i in range(1, 10)] + ["10t", "10c"]
    print("Mean held-out exact chat (%) by epoch. 10t = before chat, 10c = after chat.")
    print("size arm", *stages)
    for size in ("s", "m", "l"):
        for arm in ARMS:
            runs = [data[size, arm, seed] for seed in range(3)]
            scores = [[p.probe for run in runs for p in run if p.stage == stage] for stage in stages]
            print(size, arm, *(f"{mean(xs):.2f}" if len(xs) == 3 else "-" for xs in scores))

    for threshold in thresholds:
        print(f"\nFirst observed probe >= {threshold:g}% (stage/minutes for seeds 0,1,2).")
        print("size arm seed0 seed1 seed2 mean_timed_minutes timed/3")
        for size in ("s", "m", "l"):
            for arm in ARMS:
                hits = [first_hit(data[size, arm, seed], threshold) for seed in range(3)]
                timed = [h.seconds / 60 for h in hits if h and h.seconds is not None]
                cells = []
                for h in hits:
                    if h is None:
                        cells.append("miss")
                    else:
                        minutes = "-" if h.seconds is None else f"{h.seconds / 60:.2f}"
                        cells.append(f"{h.stage}/{minutes}")
                print(size, arm, *cells, f"{mean(timed):.2f}" if timed else "-", f"{len(timed)}/3")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thresholds", nargs="+", type=float, default=[60, 70])
    args = parser.parse_args()
    report(curves(), args.thresholds)
