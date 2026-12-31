"""The `read` records: a table in a format, then two to four questions
of it, each answered on one line (§3.1).

    Файл покупки.csv:
    товар,ціна,кількість
    хліб,28,3
    молоко,42,2
    > Які товари дорожчі за 30?
    < Молоко.

A record is drawn once (`Read`) and told in each language (`render`):
the lead, the data bare or fenced, the first question before or after
it, and every question in one of the language's wordings — a question
people ask of that column («Скільки років Марті?») or one that names
the column as the data does («Що записано в стовпці «Вік» у рядку
«Марта»?»). Every answer is the rows', worked out by `tasks`.
"""

from __future__ import annotations

import random
import re
import zlib
from dataclasses import dataclass

from nsm.core.realize import capitalized
from nsm.core.structured import tasks, world, write
from nsm.core.structured.tasks import Ask
from nsm.core.structured.world import FORMATS, SCHEMAS, Table, Told

RECORDS = 1000            # read records a language (§8)
HELD_EVERY = 10           # one record in ten shows what probe holds out
GROUPS = ("schema", "cell", "size", "names")
CELLS = {tuple(c) for c in world.HELD["cells"]}
TABLE_LIKE = {"md_table", "html_table", "fixed"}
LIST_LIKE = {"md_list", "md_numbered", "html_list"}
SLOT = re.compile(r"\{(\w+)(?::(\w+))?\}")
QUOTES = "«»“”„\""
QUOTED = "[«“„\"]\\{{{}\\}}[»”“\"]"


@dataclass(frozen=True, slots=True)
class Read:
    table: Table
    fmt: str
    style: str
    english: bool             # CSV or TSV with the English identifiers as headers
    lead: int                 # which lead, -1 none
    fence: int                # 0 bare, 1 fenced with the format's tag, 2 a plain fence
    before: bool              # the first question before the data
    asks: tuple[Ask, ...]
    draw: str
    held: str = ""            # the held group it shows: schema, cell, size, names

    @property
    def tags(self) -> frozenset[str]:
        """What the record shows (`records.yaml` `tags`, §2.1)."""
        tags = {"structured:read", f"from:{self.fmt}", f"schema:{self.table.schema}",
                *(f"kind:{a.kind}" for a in self.asks)}
        if self.held:
            tags |= {"structured:held", f"held:{self.held}"}
        return frozenset(tags)


def _shows_cell(fmt: str, kinds) -> bool:
    return any((k, fmt) in CELLS for k in kinds)


def _draw(i: int, seed: int | None = None) -> Read | None:
    """The `i`th draw: the release's, or, with a `seed`, a fresh one
    for training, which shows no hold-out (`structured.fresh`)."""
    where = f"structured:read:{i}" if seed is None else f"structured:read:s{seed}:{i}"
    rng = random.Random(where)
    held = "" if seed is not None or i % HELD_EVERY != HELD_EVERY - 1 else GROUPS[(i // HELD_EVERY) % len(GROUPS)]
    if i % 13 == 12 and held != "schema":     # the 13th source: the rows told as text (§2.3)
        from nsm.core.structured import text
        return text.read_record(i, rng, held)
    fmt = list(FORMATS)[i % len(FORMATS)]
    schemas = [s for s in SCHEMAS.values() if s.held == (held == "schema")]
    schema = rng.choice(schemas)
    lo, hi = world.PROBE_ROWS if held == "size" else world.ROWS
    rows = min(rng.randint(lo, hi), schema.most_rows)
    columns = world.PROBE_COLUMNS if held == "size" else rng.randint(*world.COLUMNS)
    if held == "size" and rows < lo:
        return None
    table = world.draw(rng, schema.id, rows, columns, held == "names")
    if table.shape not in FORMATS[fmt].holds:
        return None
    if table.commas and fmt in LIST_LIKE:
        return None                 # a list's line could not be cut into its cells
    kinds = list(tasks.READ)
    rng.shuffle(kinds)
    if held == "cell":
        cell = [k for k, f in world.HELD["cells"] if f == fmt and k in tasks.READ]
        if not cell:
            return None
        kinds = cell + [k for k in kinds if k not in cell]
    else:
        kinds = [k for k in kinds if (k, fmt) not in CELLS]
    asks = tasks.draw(rng, table, kinds[:rng.randint(2, 4)])
    if len(asks) < 2 or held == "cell" and not _shows_cell(fmt, [a.kind for a in asks]):
        return None
    f = FORMATS[fmt]
    return Read(table, fmt, rng.choice(f.styles), fmt in ("csv", "tsv") and rng.random() < world.DATA["english_headers"],
                rng.randrange(-4, 8), rng.randrange(3), rng.random() < 0.25, asks, where, held)


def made() -> list[Read]:
    out, i = [], 0
    while len(out) < RECORDS:
        r = _draw(i)
        if r is not None:
            out.append(r)
        i += 1
    return out


# --- the words ----------------------------------------------------------------

def pick(options: list, key: str):
    return options[zlib.crc32(key.encode("utf-8")) % len(options)]


def say(lang, text: str) -> str:
    """A line as written: a capital, the language's euphony."""
    return capitalized(lang.fill(capitalized(text.strip())))


def shown(told: Told, fmt: str, r: int, c: int) -> str:
    """A cell as the format writes it: `true` in JSON, «так» in a table."""
    v = told.rows[r][c].data
    if fmt in FORMATS and FORMATS[fmt].data:
        return ("true" if v else "false") if isinstance(v, bool) else str(v)
    return told.human(told.rows[r][c])


def joined(lang, words: list[str]) -> str:
    w = lang.structured["read"]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + w["and"] + words[-1]


@dataclass(frozen=True, slots=True)
class Slots:
    """What a question and its answer say, as the text writes it: the
    validator fills the same frames from the text alone."""
    schema: str
    column: str               # the column's English identifier; "" none
    op: str
    field: bool               # JSON or YAML: «у полі», not «у стовпці»
    words: dict               # slot → text: column, row, value, n, rows, total, steps
    forms: dict               # row, value → the word's forms in its cases
    found: int = 0            # the rows a count found
    gender: str = ""          # the row's key: a man's (m) or a woman's (f) name
    yes: bool | None = None   # a yes-no's answer
    own: bool = False         # only the questions people ask of the column: the data is text


def frames(lang, s: Slots) -> list[tuple[str, str]]:
    """The question and answer frames of the language that can ask this:
    those people ask of the schema's column, then those that name the
    column as the data does."""
    w = lang.structured["read"]
    own = w.get("ask", {}).get(s.schema, {})
    own = own.get("count", {}).get("times", []) if s.op == "times" else \
        own.get(s.column, {}).get(s.op, [])
    generic = [] if s.own else w.get("yesno" if s.op == "yes" else s.op, [])
    return [(f[0], f[1]) for f in [*own, *generic] if len(f) < 3 or f[2] == s.gender]


def fill(lang, frame: str, s: Slots) -> str | None:
    """A frame with its slots filled, or None where a word lacks a form."""
    w = lang.structured["read"]
    words = dict(s.words)
    place = "field" if s.field else "table"
    words["in_column"] = w["in_column"][place].format(column=words.get("column", ""))
    words["in_row"] = w["in_row"][place].format(row=words.get("row", ""))
    for name in ("value", "row"):           # «Соняшник» has its own quotes
        if words.get(name) and words[name][0] in QUOTES:
            frame = re.sub(QUOTED.format(name), "{" + name + "}", frame)
    out, last = [], 0
    for m in SLOT.finditer(frame):
        name, case = m.groups()
        if name == "n" and case:
            value = w["counts"][case][s.found]
        elif case:
            value = s.forms.get(name, {}).get(case)
        else:
            value = words.get(name)
        if value is None:
            return None
        out += [frame[last:m.start()], value]
        last = m.end()
    return "".join(out + [frame[last:]])


def phrased(lang, s: Slots) -> list[tuple[str, str]]:
    """Every wording of a question and its answer, as written."""
    w = lang.structured["read"]
    out = []
    for q, ans in frames(lang, s):
        if s.op in ("count", "count_all") and s.found > 3:
            ans = ans.replace(": {rows}", "")
        if s.yes is not None:
            ans = w["answers"]["yes" if s.yes else "no"]
        question, answer = fill(lang, q, s), fill(lang, ans, s)
        if question and answer:
            out.append((say(lang, question), say(lang, answer)))
    return out


def ask_lines(lang, r: Read, told: Told, names: list[str], a: Ask) -> tuple[str, str] | None:
    """The question and its answer, in the wording `a` picks of those
    whose slots the row's words can fill."""
    t = r.table
    rows = tasks.found(t, a) if a.op in ("count_all", "count", "equal", "more", "less") else []
    words = {"column": names[a.column] if a.column >= 0 else "", "n": str(a.n),
             "rows": joined(lang, [shown(told, r.fmt, j, 0) for j in rows]) if rows else ""}
    if a.row >= 0:
        words["row"] = shown(told, r.fmt, a.row, 0)
    target = a.other if a.other >= 0 else a.row
    if a.op == "yes":
        words["value"] = "true" if r.fmt in FORMATS and FORMATS[r.fmt].data else told.yes
    elif target >= 0 and a.column >= 0:
        words["value"] = shown(told, r.fmt, target, a.column)
    if a.op == "sum":
        values = [row[a.column] for row in t.rows]
        words["total"] = str(sum(values))
        words["steps"] = " + ".join(map(str, values)) + f" = {sum(values)}"
    if a.op == "times":
        price, count = (t.rows[a.row][t.columns.index(c)] for c in ("price", "count"))
        words["total"] = str(price * count)
        words["steps"] = f"{price} × {count} = {price * count}"
    forms = {"row": told.rows[a.row][0].forms if a.row >= 0 else {},
             "value": told.rows[target][a.column].forms if target >= 0 and a.column >= 0 else {}}
    s = Slots(t.schema, t.columns[a.column] if a.column >= 0 else "", a.op, r.fmt in ("json", "yaml"),
              words, forms, len(rows), told.rows[a.row][0].gender if a.row >= 0 else "",
              tasks.truth(t, a) if a.kind == "yesno" else None, r.fmt == "text")
    options = phrased(lang, s)
    return options[a.wording % len(options)] if options else None


def presented(lang, schema: str, fmt: str, style: str, lead: int, fence: int, draw: str,
              names: list[str], body: str) -> list[str]:
    """The data as a record shows it: a lead or none — one that names the
    columns before a list whose lines name none —, the data bare or in a
    fence with its tag or a plain one."""
    w = lang.structured
    f = FORMATS[fmt]
    own = w["schemas"][schema]
    title = pick(own["title"], draw)
    if fence:
        body = f"```{f.fence if fence == 1 else ''}\n{body}\n```"
    line = ""
    if (fmt, style) in write.NAMELESS:
        columns = ", ".join(n.lower() if w.get("lower") else n for n in names)
        line = pick(w["named"], draw).format(title=title, columns=columns)
    elif lead >= 0:
        leads = list(w["leads"]["any"])
        leads += w["leads"]["table"] if fmt in TABLE_LIKE else w["leads"]["list"] if fmt in LIST_LIKE else []
        line = leads[lead % len(leads)].format(title=title, file=pick(own["file"], draw), ext=f.ext)
    return ([line] if line else []) + [body]


def render(lang, r: Read) -> str | None:
    """The record in the language; None where its words cannot tell it
    or it would go over the cap."""
    if r.fmt == "text":
        from nsm.core.structured import text
        return text.render_read(lang, r)
    w = lang.structured
    told = world.told(lang, r.table)
    if told is None:
        return None
    f = FORMATS[r.fmt]
    names = list(told.keys) if f.data and r.fmt not in ("csv", "tsv") or r.english else list(told.headers)
    own = w["schemas"][r.table.schema]
    title = pick(own["title"], r.draw)
    body = write.write(r.fmt, r.style, told, names, title)
    pairs = [ask_lines(lang, r, told, names, a) for a in r.asks]
    if None in pairs:
        return None
    data = presented(lang, r.table.schema, r.fmt, r.style, r.lead, r.fence, r.draw, names, body)
    lines = []
    for i, (q, a) in enumerate(pairs):
        lines += [f"> {q}", *data, f"< {a}"] if i == 0 and r.before else (
            [*data, f"> {q}", f"< {a}"] if i == 0 else [f"> {q}", f"< {a}"])
    text = "\n".join(lines)
    return text if world.fits(text) else None
