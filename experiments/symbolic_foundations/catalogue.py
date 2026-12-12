"""Regenerate the case catalogue table inside DATA.md.

    python -m experiments.symbolic_foundations.catalogue

The table between the `catalogue:start`/`catalogue:end` markers in
DATA.md is generated from CASES + DESCRIBE in cases.py, so the
documentation cannot drift from the generators. Run this after adding
a case (test_cases.test_every_case_is_described fails until DESCRIBE
has the new case).
"""

from __future__ import annotations

import sys
from pathlib import Path

from experiments.symbolic_foundations.cases import CASES, DESCRIBE

HERE = Path(__file__).resolve().parent
START, END = "<!-- catalogue:start -->", "<!-- catalogue:end -->"


def table() -> str:
    rows = ["| case | level | what it asks | prompt intent | needs (hypothesised) |",
            "|---|---|---|---|---|"]
    for case, (level, intent, prereq) in CASES.items():
        needs = ", ".join(f"`{p}`" for p in prereq) or "—"
        rows.append(f"| `{case}` | {level} | {DESCRIBE[case]} | {intent} | {needs} |")
    return "\n".join(rows)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    path = HERE / "DATA.md"
    text = path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit("DATA.md lacks the catalogue markers")
    head, rest = text.split(START, 1)
    _old, tail = rest.split(END, 1)
    path.write_text(f"{head}{START}\n{table()}\n{END}{tail}", encoding="utf-8")
    print(f"{len(CASES)} cases -> DATA.md catalogue")


if __name__ == "__main__":
    main()
