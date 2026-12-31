"""`text` as a source (§2.3): the rows of a table told in sentences, in
the words of the record types that already say them, for `read` and
`convert` records.

    Оля — лікарка, їй 34 роки. Оля живе у Львові. Тарас — водій, йому 41 рік.
    > Хто найстарший?
    < Тарас: 41.

A person's work and age are the `people` records' own sentence (its
`profile` and `years`), where they live the sentence the `transform`
records give a city by. Only `people` tables are told so, with the
columns those sentences say. A `read` record asks only the questions
people ask of a column, never one that names a column the text has not.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from nsm.core import people
from nsm.core.structured import read as R
from nsm.core.structured import tasks, world
from nsm.core.structured.world import Table, Told

SCHEMA = "people"
TOLD = ({"work", "age"}, {"work", "age", "city"}, {"city"})        # what the sentences can say
WORKS = ("doctor", "teacher", "cook", "driver", "seller")                   # the people records' works
SHARE = 13                # one draw in this many tells its rows as text, as the 13th source of twelve


def fits(table: Table) -> bool:
    """Whether the sentences can tell every cell of the table."""
    if table.schema != SCHEMA or set(table.columns[1:]) not in TOLD:
        return False
    if "work" in table.columns:
        w = table.columns.index("work")
        return all(row[w] in WORKS for row in table.rows)
    return True


def draw(rng: random.Random, rows: int, held_names: bool) -> Table | None:
    """A people table the sentences can tell, or None."""
    for _ in range(30):
        table = world.draw(rng, SCHEMA, rows, rng.randint(2, 4), held_names)
        if fits(table):
            return table
    return None


def sentences(lang, table: Table, told: Told) -> str | None:
    """The rows told: a person's work and age in the `people` records'
    sentence, where they live in the city sentence; None where the
    language lacks a word."""
    p = lang.structured["transform"]["facts"]["city"]
    out = []
    for raw, row in zip(table.rows, told.rows):
        cells = dict(zip(table.columns, row))
        values = dict(zip(table.columns, raw))
        name, g = cells["name"], values["name"][0]
        if "age" in cells and "work" in cells:
            work = lang.people["works"].get(values["work"], {}).get(g)
            if work is None:
                return None
            out.append(R.say(lang, lang.people["profile"].format(
                a=name.forms, work=work, age=people.years(lang, values["age"]),
                ga=people.agreeing(lang, g))))
        elif "age" in cells:
            return None
        if "city" in cells:
            city = cells["city"].forms.get("in")
            if city is None:
                return None
            out.append(R.say(lang, p.replace("{row}", name.data).replace("{value:in}", city)))
    return " ".join(out)


@dataclass(frozen=True, slots=True)
class TextRead:
    table: Table
    asks: tuple[tasks.Ask, ...]
    before: bool
    draw: str
    held: str = ""
    fmt: str = "text"
    style: str = ""
    lead: int = -1
    fence: int = 0
    english: bool = False

    @property
    def tags(self) -> frozenset[str]:
        tags = {"structured:read", "from:text", f"schema:{self.table.schema}",
                *(f"kind:{a.kind}" for a in self.asks)}
        if self.held:
            tags |= {"structured:held", f"held:{self.held}"}
        return frozenset(tags)


def own_ops(lang) -> dict[str, set[str]]:
    """The questions people ask of each column of a people table."""
    ask = lang.structured["read"].get("ask", {}).get(SCHEMA, {})
    return {column: set(ops) for column, ops in ask.items()}


def read_record(i: int, rng: random.Random, held: str) -> TextRead | None:
    from nsm.core.realize import Language
    lo, hi = world.PROBE_ROWS if held == "size" else (2, 4)
    table = draw(rng, rng.randint(lo, hi), held == "names")
    if table is None:
        return None
    ops = own_ops(Language.load("uk"))
    kinds = [k for k in tasks.READ if k != "count" or "city" in table.columns]
    rng.shuffle(kinds)
    found = []
    for kind in kinds:
        options = [a for a in tasks.options(table, kind)
                   if a.column > 0 and a.op in ops.get(table.columns[a.column], ())]
        if options:
            a = rng.choice(options)
            found.append(tasks.Ask(a.kind, a.op, a.column, a.row, a.other, a.n, rng.randrange(1 << 16)))
    if len(found) < 2:
        return None
    return TextRead(table, tuple(found[:rng.randint(2, 4)]), rng.random() < 0.25,
                    f"structured:read:text:{i}", held)


def render_read(lang, r: TextRead) -> str | None:
    told = world.told(lang, r.table)
    if told is None:
        return None
    data = sentences(lang, r.table, told)
    if not data:
        return None
    pairs = [R.ask_lines(lang, r, told, list(told.headers), a) for a in r.asks]
    if None in pairs:
        return None
    lines = []
    for n, (q, a) in enumerate(pairs):
        lines += [f"> {q}", data, f"< {a}"] if n == 0 and r.before else (
            [data, f"> {q}", f"< {a}"] if n == 0 else [f"> {q}", f"< {a}"])
    text = "\n".join(lines)
    return text if world.fits(text) else None
