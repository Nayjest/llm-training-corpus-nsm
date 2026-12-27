"""The notation-transfer test's table: for each arm and skill, the share
of held-out problems answered right in words (the transfer), of
problems shown in words, of held-out problems in the `via` form and in
digits, as the mean of the seeds with its range.

    python -m experiments.notation.analyze            # writes results.md
"""

from __future__ import annotations

import json
from pathlib import Path

from experiments.notation.run import MIXES, SKILLS, TASKS

HERE = Path(__file__).resolve().parent
NAMES = {"held_words": "held out, in words", "seen_words": "shown in words",
         "held_via": "held out, via digits", "held_digits": "held out, in digits"}


def load(lang: str = "uk") -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = {}
    for path in sorted((HERE / "results").glob(f"*_{lang}_s*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        runs.setdefault(run["arm"], []).append(run)
    return runs


def cell(values: list[float]) -> str:
    mean = 100 * sum(values) / len(values)
    if len(values) == 1:
        return f"{mean:.1f}"
    return f"{mean:.1f} ({100 * min(values):.0f}–{100 * max(values):.0f})"


def table(runs: dict[str, list[dict]]) -> str:
    lines = []
    for task in TASKS:
        lines += [f"### {NAMES[task]}", "",
                  "| arm | seeds | " + " | ".join(f"`{s}`" for s in SKILLS) + " |",
                  "|---|---:|" + "---:|" * len(SKILLS)]
        for arm in MIXES:
            if arm not in runs:
                continue
            row = [cell([r["final"][f"{task}@{s}"] for r in runs[arm]]) for s in SKILLS]
            lines.append(f"| {arm} | {len(runs[arm])} | " + " | ".join(row) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    runs = load()
    text = ("# Notation transfer: results\n\n"
            "Written by `python -m experiments.notation.analyze` from `results/`. "
            "Exact match of the whole answer at the last step, in percent: "
            "the mean of the seeds, their range in brackets.\n\n" + table(runs))
    (HERE / "results.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
