"""Probe the archived gap and score the current bench independently of synthetic training."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from training import bench

from .groups import ANSWERS, LANGS


def polar(item):
    """A sole accepted answer, yes or no in the question's own language."""
    if len(item["expect"]) == 1:
        for index, value in enumerate(ANSWERS[item["lang"]][:2]):
            if item["expect"][0].strip().casefold() == value[:-1].casefold():
                return ("yes", "no")[index]
    return None


def audit():
    root = Path(__file__).resolve().parents[2] / "fast_study" / "results"
    release = json.loads((root / "release.json").read_text("utf-8"))
    cases = release["cases"]
    indices = [i for i, item in enumerate(cases) if polar(item)]
    selected = [cases[i] for i in indices]
    counts = Counter(map(polar, selected))
    report = {"version": release["data"]["version"], "questions": counts}
    for arm, prefix in (("packed", ""), ("value_gated", "value_gated-")):
        passed = Counter()
        for size in "sml":
            for seed in range(3):
                path = root / f"{prefix}{size}{seed}" / f"{arm}.json"
                replies = json.loads(path.read_text("utf-8"))["answers"]
                if len(replies) != len(cases):
                    raise ValueError(f"{path} does not match archived cases")
                rows = bench.score(selected, [replies[i] for i in indices])
                for item, row in zip(selected, rows, strict=True):
                    if row["passed"]:
                        passed.update(("all", polar(item), size, item["lang"]))
        report[arm] = passed
    return report


def panels(limit: int | None):
    """Take a fixed sample per language and panel, or the full current bench."""
    result = {"polar": [], "rest": []}
    rng = random.Random(29)
    items = bench.items()
    for lang in LANGS:
        for name, rows in result.items():
            pool = [i for i in items if i["lang"] == lang and bool(polar(i)) == (name == "polar")]
            rows.extend(pool if limit is None else rng.sample(pool, min(limit, len(pool))))
    return result


def tally(flags):
    flags = list(flags)
    return {"passed": sum(flags), "total": len(flags), "rate": sum(flags) / len(flags) if flags else None}


def paired(before, after):
    """Keep wins and regressions even when net change is zero."""
    pairs = list(zip(before, after, strict=True))
    won = sum(not x and y for x, y in pairs)
    lost = sum(x and not y for x, y in pairs)
    return {"won": won, "lost": lost, "delta_pp": 100 * (won - lost) / len(pairs),
            "retained": tally(y for x, y in pairs if x)}


def summarize_groups(rows):
    from .groups import LABELS, RELATIONS

    return {
        "whole": tally(r["whole"] for r in rows),
        "yes_no_pair": tally(all(r["exact"][:2]) for r in rows),
        "forced_whole": tally(r["forced_whole"] for r in rows),
        "exact": tally(x for r in rows for x in r["exact"]),
        "by_label": {k: tally(r["exact"][i] for r in rows) for i, k in enumerate(LABELS)},
        "whole_by_language": {k: tally(r["whole"] for r in rows if r["lang"] == k) for k in LANGS},
        "whole_by_relation": {k: tally(r["whole"] for r in rows if r["relation"] == k) for k in RELATIONS},
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
