"""The kinds of the structured records: what each asks of a table, and
its answer, computed from the drawn rows (§3).

`read` asks of one cell, a count, the rows that meet a condition, a sum,
the most or the least, a yes-no about a cell:

| kind | ops | answer |
|---|---|---|
| lookup | lookup | the cell |
| count | count_all, count | how many rows, or how many hold a value, and which |
| filter | equal, more, less | the keys of the rows found, in table order |
| sum | sum, times | a column's total, or a price times a count |
| extreme | most, least | the row and its value |
| yesno | yesno, yes | yes or no, as often one as the other |

An ask names columns and rows by their place, so it is the same in every
language; `wording` picks one of the language's wordings.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from nsm.core.structured.world import SCHEMAS, Table

READ = ("lookup", "count", "filter", "sum", "extreme", "yesno")
WORDS = ("person", "pet", "city", "object", "colour", "word", "day", "skill", "shop", "pair")


@dataclass(frozen=True, slots=True)
class Ask:
    kind: str
    op: str
    column: int = -1          # its place in the table's columns; -1 none
    row: int = -1             # the row asked of
    other: int = -1           # the row whose value a count, a filter or a yes-no compares with
    n: int = 0                # the number of `more` and `less`
    wording: int = 0


def _cols(t: Table, *kinds: str) -> list[int]:
    s = SCHEMAS[t.schema]
    return [i for i, c in enumerate(t.columns) if i and s.column(c).kind in kinds]


def _numbers(t: Table, adds: bool = False) -> list[int]:
    s = SCHEMAS[t.schema]
    return [i for i in _cols(t, "number") if not adds or s.column(t.columns[i]).adds]


def _firsts(t: Table, c: int) -> list[int]:
    """The first row of each value a column holds."""
    seen: dict = {}
    for r, row in enumerate(t.rows):
        seen.setdefault(row[c], r)
    return list(seen.values())


def options(t: Table, kind: str) -> list[Ask]:
    """Every ask of a kind the table allows."""
    rows = range(len(t.rows))
    words = _cols(t, *WORDS)
    # a word that agrees with its row («синя чашка», «синій м'яч») is one
    # value in two words: it is asked of, never compared
    same = [c for c in words if not SCHEMAS[t.schema].column(t.columns[c]).agrees]
    if kind == "lookup":
        return [Ask(kind, "lookup", c, r) for c in words + _numbers(t) for r in rows]
    if kind == "count":
        return [Ask(kind, "count_all")] + [Ask(kind, "count", c, other=j)
                                           for c in same for j in _firsts(t, c)]
    if kind == "filter":
        out = [Ask(kind, "equal", c, other=j) for c in same for j in _firsts(t, c)]
        for c in _cols(t, "yesno"):
            yes = [r for r in rows if t.rows[r][c]]
            out += [Ask(kind, "equal", c, other=yes[0])] if yes else []
        for c in _numbers(t):
            values = sorted({row[c] for row in t.rows})
            out += [Ask(kind, "more", c, n=v) for v in values[:-1]]
            out += [Ask(kind, "less", c, n=v) for v in values[1:]]
        return out
    if kind == "sum":
        out = [Ask(kind, "sum", c) for c in _numbers(t, adds=True)] if len(t.rows) > 1 else []
        if {"price", "count"} <= set(t.columns):
            out += [Ask(kind, "times", row=r) for r in rows]
        return out
    if kind == "extreme":
        out = []
        for c in _numbers(t):
            values = [row[c] for row in t.rows]
            if len(values) > 1 and values.count(max(values)) == 1:
                out.append(Ask(kind, "most", c, values.index(max(values))))
            if len(values) > 1 and values.count(min(values)) == 1:
                out.append(Ask(kind, "least", c, values.index(min(values))))
        return out
    if kind == "yesno":
        out = [Ask(kind, "yes", c, r) for c in _cols(t, "yesno") for r in rows]
        for c in same + _numbers(t):
            for r in rows:
                out.append(Ask(kind, "yesno", c, r, other=r))
                out += [Ask(kind, "yesno", c, r, other=j) for j in _firsts(t, c) if t.rows[j][c] != t.rows[r][c]]
        return out
    raise ValueError(kind)


def truth(t: Table, a: Ask) -> bool:
    """A yes-no's answer."""
    if a.op == "yes":
        return bool(t.rows[a.row][a.column])
    return t.rows[a.row][a.column] == t.rows[a.other][a.column]


def draw(rng: random.Random, t: Table, kinds: list[str]) -> tuple[Ask, ...]:
    """One ask of each kind the table allows, none about the same cell
    twice; a yes-no is yes half the time."""
    out, cells = [], set()
    for kind in kinds:
        found = [a for a in options(t, kind) if (a.column, a.row) not in cells or a.row < 0]
        if kind == "yesno" and found:
            want = rng.random() < 0.5
            found = [a for a in found if truth(t, a) == want]       # none: no yes-no here
        if not found:
            continue
        a = rng.choice(found)
        cells.add((a.column, a.row))
        out.append(Ask(a.kind, a.op, a.column, a.row, a.other, a.n, rng.randrange(1 << 16)))
    return tuple(out)


def found(t: Table, a: Ask) -> list[int]:
    """The rows a count or a filter finds, in table order."""
    if a.op == "count_all":
        return list(range(len(t.rows)))
    if a.op in ("count", "equal"):
        return [r for r, row in enumerate(t.rows) if row[a.column] == t.rows[a.other][a.column]]
    if a.op == "more":
        return [r for r, row in enumerate(t.rows) if row[a.column] > a.n]
    if a.op == "less":
        return [r for r, row in enumerate(t.rows) if row[a.column] < a.n]
    raise ValueError(a.op)
