"""Answers right by the form a story is laid out in.

    python -m training.forms                         # the groups of the three largest models
    python -m training.forms qwen3-l-c-e10 d0.24.0   # groups whose name holds these words

A story record is told in one of a few forms (`nsm.core.forms`): plain
prose, with a title, with a question asked first, its events as a
numbered list, its opening as a Markdown table, or as lines of speech.
records.yaml keeps no form, so `form_of` reads it from the text by its
markup alone, the same in every language.

The forms do not tell the same scenes: only an opening that says who has
what, or what lies where, can be a table. So beside the raw share of
answers right, each form is set against plain prose of the same record
types (`matched`): per type, the plain share right, weighted by the
form's answers of that type. The gap is the form's own effect on the
records it is drawn for, up to what the scenes of one type still differ
in.

`table: from the table` are the answers of tables that only the table
holds: each word of the answer is in a cell and not all of them are in
the text after it. Words are matched by their first four letters, so
«Сержа» is found in «Серж»; it is a rough cut, not a parse.
"""

from __future__ import annotations

import math
import re
import sys
from collections import defaultdict

from nsm.core.kinds import RECORDS
from training import report

FORMS = ("plain", "titled", "asked_first", "listed", "table", "table: from the table", "lines")
QA = ("> ", "< ")
NUMBERED = re.compile(r"\d+\. ")
# a title is a line of its own that a sentence does not end
CLOSED = re.compile(r"[.!?:;…»\"”']$")
WORDS = re.compile(r"\w{3,}")


def form_of(text: str) -> str:
    """The form of a story record, from its text: `table` where a line is
    a Markdown table's rule, `listed` where one is numbered, `asked_first`
    where a question comes before the text, `titled` where an open first
    line stands before it, `lines` where the text is more than one line
    (speech), else `plain`."""
    lines = text.split("\n")
    if any(line.startswith("|---") for line in lines):
        return "table"
    if any(NUMBERED.match(line) for line in lines):
        return "listed"
    if len(lines) > 1 and lines[0].startswith("> ") and not lines[1].startswith(QA):
        return "asked_first"
    if len(lines) > 1 and not lines[0].startswith(QA) and not lines[1].startswith(QA):
        return "lines" if CLOSED.search(lines[0]) else "titled"
    return "plain"


def stems(text: str) -> set[str]:
    return {w[:4] for w in WORDS.findall(text.casefold())}


def from_table(text: str, gold: str) -> bool:
    """Whether only the table of a record holds the answer `gold`."""
    lines = text.split("\n")
    cells = stems(" ".join(line for line in lines if line.startswith("|")))
    told = stems(" ".join(line for line in lines if not line.startswith(("|", *QA))))
    said = stems(gold)
    return bool(said) and said <= cells and not said <= told


def story_rows(rows: dict) -> list[tuple[str, str, str, bool]]:
    """(split, form, type, right) of each answer of a story record."""
    found = []
    texts = {}
    for (lang, split, record, _), r in rows.items():
        if r["type"] in RECORDS or r.get("told"):
            continue
        key = (lang, split, r["version"])
        if key not in texts:
            texts[key] = report.records(lang, split, r["version"])
        text = texts[key][record]
        form = form_of(text)
        found.append((split, form, r["type"], r["right"]))
        if form == "table" and from_table(text, r["gold"]):
            found.append((split, "table: from the table", r["type"], r["right"]))
    return found


def rates(found: list[tuple[str, str, str, bool]], split: str) -> dict[str, tuple[int, float, float]]:
    """Per form: answers, share right, and the share plain prose of the
    same types gets (types plain never tells are left out of both)."""
    by = defaultdict(lambda: defaultdict(list))
    for s, form, kind, right in found:
        if s == split:
            by[form][kind].append(right)
    plain = {k: sum(v) / len(v) for k, v in by["plain"].items()}
    out = {}
    for form in FORMS:
        kinds = {k: v for k, v in by[form].items() if k in plain}
        n = sum(len(v) for v in kinds.values())
        if n:
            out[form] = (n, sum(sum(v) for v in kinds.values()) / n,
                         sum(plain[k] * len(v) for k, v in kinds.items()) / n)
    return out


def spread(values: list[float]) -> str:
    if not values:
        return "—"
    mean = sum(values) / len(values)
    if len(values) == 1:
        return f"{100 * mean:.1f}%"
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
    return f"{100 * mean:.1f} ± {100 * sd:.1f}%"


def table(name: str, seeds: list[dict], split: str) -> list[str]:
    per = [rates(story_rows(report.answers(r["folder"] / "eval" / f"d{r['dataset']['version']}")), split)
           for r in seeds]
    lines = [f"{name} ({len(seeds)} seed{'s' * (len(seeds) > 1)}), {split}:", "",
             "| form | answers | right | plain, same types | gap |", "|---|---:|---:|---:|---:|"]
    for form in FORMS:
        got = [p[form] for p in per if form in p]
        if not got:
            continue
        right = [g[1] for g in got]
        matched = [g[2] for g in got]
        gap = [a - b for a, b in zip(right, matched)]
        lines.append(f"| {form} | {got[0][0]} | {spread(right)} | {spread(matched)} | "
                     f"{spread(gap).replace('%', ' pp')} |")
    return lines + [""]


def main(words: list[str]) -> None:
    groups = report.groups(report.runs())
    chosen = [n for n in groups if all(w in n for w in words)] if words else list(groups)[-3:]
    for name in chosen:
        for split in ("valid", "probe"):
            print("\n".join(table(name, groups[name], split)))


if __name__ == "__main__":
    main(sys.argv[1:])
