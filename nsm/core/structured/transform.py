"""The `transform` records: a table in a format, a request to change it,
and the answer, the changed table in the same format as a fenced block
(§3.2).

    | Ім'я | Вік |
    |---|---|
    | Оля | 34 |
    | Тарас | 41 |
    > Упорядкуй рядки за стовпцем «Вік», від найбільшого до найменшого.
    < ```
    | Ім'я | Вік |
    |---|---|
    | Тарас | 41 |
    | Оля | 34 |
    ```

The operations (`Op`):

| op | what it does | formats |
|---|---|---|
| sort_rows | rows by a column, up or down; words by the language's alphabet | every format of rows |
| sort_keys | the keys of each object or mapping in order | json, yaml |
| align | a Markdown table padded, numbers to the right where asked; aligned text with numbers to the right | md_table, fixed |
| add_total | a last column: the price times the count | those that name their columns |
| add_text | a last column whose values the sentences before the data give | those that name their columns |
| drop | one or two columns away | those that name their columns |
| rename | a column or key named otherwise | those that name their columns |
| select | only these columns, in this order | those that name their columns |
| filter | only the rows a value or a number finds | every format of rows |

A request may chain two of them (`CHAINS`), never more. Each is worded
by `requests`, which the validator calls with the table it reads back,
so a request is one the language says of what the text shows.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

from nsm.core.structured import read as R
from nsm.core.structured import world, write
from nsm.core.structured.world import FORMATS, SCHEMAS, Cell, Table, Told

RECORDS = 800             # transform records a language (§8)
HELD_EVERY = 10
NAMED = {"md_table", "md_headings", "md_list", "csv", "tsv", "json", "yaml", "kv", "fixed", "html_table"}
COLUMNS_OPS = {"add_total", "add_text", "drop", "rename", "select"}
ROWS_OPS = {"sort_rows", "filter"}
SINGLE = ("sort_rows", "sort_keys", "align", "add_total", "add_text", "drop", "rename", "select", "filter")
CHAINS = (("add_total", "drop"), ("select", "rename"), ("filter", "sort_rows"),
          ("drop", "sort_rows"), ("drop", "rename"))
CELLS = {tuple(c) for c in world.HELD["cells"]}
KIND = {"rename": "rename", "sort_rows": "sort_rows"}       # the ops that are a held cell's task
TEXT_COLUMN = {"people": "city"}     # a column add_text takes from sentences


@dataclass(frozen=True, slots=True)
class Op:
    op: str
    columns: tuple[int, ...] = ()   # places in the table the op meets
    down: bool = False              # sort_rows: from the largest; align: numbers to the right
    test: str = ""                  # filter: equal, more, less
    row: int = -1                   # filter equal: the row whose value it keeps
    n: int = 0                      # filter more, less: the number
    alias: int = 0                  # rename: which other name
    wording: int = 0


@dataclass(frozen=True, slots=True)
class Transform:
    table: Table
    fmt: str
    style: str
    english: bool
    lead: int
    fence: int                      # the input bare (0), fenced with its tag (1), plain (2)
    before: bool                    # the request before the data
    order: tuple[int, ...]          # the input's columns as places of the table (sort_keys shuffles them)
    ops: tuple[Op, ...]
    tagged: bool                    # the answer's fence has the format's tag
    draw: str
    held: str = ""

    @property
    def tags(self) -> frozenset[str]:
        tags = {"structured:transform", f"from:{self.fmt}", f"to:{self.fmt}",
                f"schema:{self.table.schema}", *(f"kind:{o.op}" for o in self.ops)}
        if self.held:
            tags |= {"structured:held", f"held:{self.held}"}
        return frozenset(tags)


# --- a sheet: the table as a record shows it, and changed --------------------

@dataclass(frozen=True, slots=True)
class Ways:
    """How a record names and writes things: `field` — JSON or YAML, so
    «у полі», not «у стовпці»; `english` — its columns are the English
    identifiers; `data` — a yes-no written `true`, not «так»."""
    field: bool
    english: bool
    data: bool


@dataclass(frozen=True, slots=True)
class Sheet:
    """Columns as identifiers, the names the data gives them, and rows of
    cells: what an operation reads and writes."""
    keys: tuple[str, ...]
    names: tuple[str, ...]
    rows: tuple[tuple[Cell, ...], ...]


def alphabet_key(lang, text: str) -> tuple[int, ...] | None:
    """A word's place by the language's alphabet (D6), its letters only:
    a hyphen, a space or an apostrophe is passed over; None for a letter
    the alphabet lacks."""
    abc, same = lang.words["alphabet"], lang.words.get("same", {})
    out = []
    for c in text.lower():
        c = same.get(c, c)
        if c in abc:
            out.append(abc.index(c))
        elif c.isalpha():
            return None
    return tuple(out)


def sort_key(lang, cell: Cell):
    v = cell.data
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return (0, v)
    k = alphabet_key(lang, str(v)) if isinstance(v, str) else None
    return None if k is None else (1, k)


def sortable(lang, sheet: Sheet, c: int) -> bool:
    keys = [sort_key(lang, row[c]) for row in sheet.rows]
    return None not in keys and len(set(keys)) == len(keys) and len({k[0] for k in keys}) == 1


def numeric(sheet: Sheet, c: int) -> bool:
    return all(isinstance(r[c].data, int) and not isinstance(r[c].data, bool) for r in sheet.rows)


def shifted(sheet: Sheet, c: int) -> bool:
    """Whether numbers put to the right move: one is shorter than the column."""
    lengths = [len(str(r[c].data)) for r in sheet.rows]
    return min(lengths) < max(lengths + [len(sheet.names[c])])


def apply(lang, sheet: Sheet, op: Op, extra: dict) -> Sheet:
    """The sheet after one operation."""
    rows, keys, names = list(sheet.rows), list(sheet.keys), list(sheet.names)
    if op.op == "sort_rows":
        c = op.columns[0]
        rows.sort(key=lambda r: sort_key(lang, r[c]), reverse=op.down)
    elif op.op == "sort_keys":
        order = sorted(range(len(keys)), key=lambda i: keys[i])
        keys, names = [keys[i] for i in order], [names[i] for i in order]
        rows = [tuple(r[i] for i in order) for r in rows]
    elif op.op in ("add_total", "add_text"):
        keys.append(extra["key"])
        names.append(extra["name"])
        rows = [(*r, v) for r, v in zip(rows, extra["cells"])]
    elif op.op == "drop":
        keep = [i for i in range(len(keys)) if i not in op.columns]
        keys, names = [keys[i] for i in keep], [names[i] for i in keep]
        rows = [tuple(r[i] for i in keep) for r in rows]
    elif op.op == "rename":
        names[op.columns[0]] = extra["name"]
    elif op.op == "select":
        keys, names = [keys[i] for i in op.columns], [names[i] for i in op.columns]
        rows = [tuple(r[i] for i in op.columns) for r in rows]
    elif op.op == "filter":
        c = op.columns[0]
        if op.test == "equal":
            rows = [r for r in rows if r[c].data == sheet.rows[op.row][c].data]
        elif op.test == "more":
            rows = [r for r in rows if r[c].data > op.n]
        else:
            rows = [r for r in rows if r[c].data < op.n]
    return Sheet(tuple(keys), tuple(names), tuple(rows))


# --- what can be asked --------------------------------------------------------

def aliases(lang, key: str, english: bool) -> list[str]:
    """The other names a column may get: English identifiers where the
    data names its columns so, the language's words elsewhere."""
    if english:
        return list(world.DATA.get("aliases", {}).get(key, ()))
    return list(lang.structured.get("aliases", {}).get(key, ()))


def options(lang, sheet: Sheet, op: str, fmt: str, style: str, ways: Ways, schema: str) -> list[Op]:
    """Every operation of a kind the sheet allows in this format."""
    n = len(sheet.keys)
    rows = len(sheet.rows)
    named = fmt in NAMED and (fmt, style) not in write.NAMELESS
    key = sheet.keys.index(SCHEMAS[schema].key) if SCHEMAS[schema].key in sheet.keys else -1
    rest = [c for c in range(n) if c != key]       # never the key
    # headings and a nested list show the key as the row's own line,
    # which no column names
    keyless = fmt == "md_headings" or fmt == "md_list" and style.endswith("nested")
    if op == "sort_rows" and rows > 1:
        return [Op(op, (c,), down) for c in (rest if keyless else range(n)) if sortable(lang, sheet, c)
                for down in (False, True)]
    if op == "sort_keys" and fmt in ("json", "yaml") and list(sheet.keys) != sorted(sheet.keys):
        return [Op(op)]
    shifts = any(numeric(sheet, c) and shifted(sheet, c) for c in range(n))
    if op == "align" and fmt == "md_table" and style in ("compact", "colons"):
        return [Op(op, down=d) for d in (False, True) if not d or shifts]
    if op == "align" and fmt == "fixed" and style == "left" and shifts:
        return [Op(op, down=True)]
    if not named and op in COLUMNS_OPS:
        return []
    if op == "drop" and n > 2:
        out = [Op(op, (c,)) for c in rest]
        return out + [Op(op, (a, b)) for a in rest for b in rest if a < b and n > 3]
    if op == "rename":
        return [Op(op, (c,), alias=k) for c in rest
                for k in range(len(aliases(lang, sheet.keys[c], ways.english)))
                if aliases(lang, sheet.keys[c], ways.english)[k] not in sheet.names]
    if op == "select" and n > 2 and not keyless:
        out = []
        for a in range(n):
            for b in range(n):
                if a != b:
                    out.append(Op(op, (a, b)))
                    out += [Op(op, (a, b, c)) for c in range(n) if c not in (a, b) and n > 3]
        return out
    if op == "add_total" and {"price", "count"} <= set(sheet.keys) and "total" not in sheet.keys:
        return [Op(op)]
    if op == "filter" and rows > 2:
        return [o for o in filters(sheet, schema, rest) if 1 < len(apply(lang, sheet, o, {}).rows) < rows]
    return []


def filters(sheet: Sheet, schema: str, rest: list[int]) -> list[Op]:
    """Every filter of a column: by a value, or by a number either way."""
    out = []
    for c in rest:
        if sheet.keys[c] in SCHEMAS[schema].agreeing:
            continue
        col = [r[c].data for r in sheet.rows]
        if numeric(sheet, c):
            out += [Op("filter", (c,), test="more", n=v) for v in sorted(set(col))[:-1]]
            out += [Op("filter", (c,), test="less", n=v) for v in sorted(set(col))[1:]]
        elif all(isinstance(v, (str, bool)) for v in col) and len(set(col)) > 1:
            firsts = {v: i for i, v in reversed(list(enumerate(col)))}
            out += [Op("filter", (c,), test="equal", row=i) for i in firsts.values()]
    return out


def total_cells(sheet: Sheet) -> list[Cell]:
    p, k = sheet.keys.index("price"), sheet.keys.index("count")
    return [Cell(r[p].data * r[k].data, {}) for r in sheet.rows]


# --- the words ----------------------------------------------------------------

def quoted(lang, names: list[str]) -> str:
    w = lang.structured
    q = w["transform"]["quote"]
    parts = [q.format(n) for n in names]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + w["read"]["and"] + parts[-1]


def requests(lang, sheet: Sheet, op: Op, ways: Ways, extra: dict) -> list[str]:
    """Every wording of the operation, as written."""
    w = lang.structured["transform"]
    place = "field" if ways.field else "table"
    names = list(sheet.names)
    frames = w[op.op]
    if isinstance(frames, dict) and place in frames:
        frames = frames[place]
    slots: dict[str, str] = {}
    if op.op == "sort_rows":
        c = op.columns[0]
        kind = "number" if numeric(sheet, c) else "word"
        slots = {"column": names[c], "order": w["orders"][kind]["down" if op.down else "up"]}
    elif op.op == "align":
        frames = w["align_right" if op.down else "align"]
    elif op.op == "drop":
        frames = frames["one" if len(op.columns) == 1 else "two"]
        slots = {"column": names[op.columns[0]], "columns": quoted(lang, [names[c] for c in op.columns])}
    elif op.op == "rename":
        slots = {"column": names[op.columns[0]], "name": extra["name"]}
    elif op.op == "select":
        slots = {"columns": quoted(lang, [names[c] for c in op.columns])}
    elif op.op == "add_total":
        slots = {"name": extra["name"], "price": names[sheet.keys.index("price")],
                 "count": names[sheet.keys.index("count")]}
    elif op.op == "add_text":
        slots = {"name": extra["name"]}
    elif op.op == "filter":
        c = op.columns[0]
        frames = frames[op.test]
        value = sheet.rows[op.row][c] if op.row >= 0 else None
        slots = {"column": names[c], "n": str(op.n),
                 "value": shown(lang, value, ways.data) if value is not None else ""}
    out = []
    for frame in frames:
        text = frame
        for k, v in slots.items():
            text = text.replace("{" + k + "}", v)
        if v_quoted(text):
            text = v_quoted(text)
        out.append(R.say(lang, text))
    return out


def v_quoted(text: str) -> str:
    """«Соняшник» has its own quotes: not «««Соняшник»»»."""
    for a, b in (("««", "«"), ("»»", "»"), ("“„", "„"), ("““", "“"), ("””", "”"), ("„„", "„")):
        text = text.replace(a, b)
    return text


def shown(lang, cell: Cell, data: bool) -> str:
    """A cell as the record writes it: `true` in JSON and CSV, «так» elsewhere."""
    v = cell.data
    if isinstance(v, bool):
        values = lang.structured["values"]
        return ("true" if v else "false") if data else values["yes" if v else "no"]
    return ", ".join(v) if isinstance(v, list) else str(v)


def extra_of(lang, sheet: Sheet, op: Op, ways: Ways, hidden: tuple | None) -> dict:
    """What an operation adds of its own: a new column's name and cells,
    a column's new name."""
    w = lang.structured
    if op.op == "add_total":
        return {"key": "total", "name": "total" if ways.english else w["columns"]["total"],
                "cells": total_cells(sheet)}
    if op.op == "add_text":
        key, cells = hidden
        return {"key": key, "name": key if ways.english else w["columns"][key], "cells": cells}
    if op.op == "rename":
        return {"name": aliases(lang, sheet.keys[op.columns[0]], ways.english)[op.alias]}
    return {}


def facts_line(lang, sheet: Sheet, key: str, cells: list[Cell]) -> str | None:
    """The sentences that give a hidden column, one a row: «Оля живе у
    Львові.»"""
    frame = lang.structured["transform"]["facts"][key]
    out = []
    for row, cell in zip(sheet.rows, cells):
        value = cell.forms.get("in")
        if value is None:
            return None
        out.append(R.say(lang, frame.replace("{row}", row[0].data).replace("{value:in}", value)))
    return " ".join(out)


# --- drawing ------------------------------------------------------------------

def _draw(i: int, seed: int | None = None) -> Transform | None:
    """The `i`th draw: the release's, or, with a `seed`, a fresh one
    for training, which shows no hold-out (`structured.fresh`)."""
    where = f"structured:transform:{i}" if seed is None else f"structured:transform:s{seed}:{i}"
    rng = random.Random(where)
    held = "" if seed is not None or i % HELD_EVERY != HELD_EVERY - 1 else R.GROUPS[(i // HELD_EVERY) % len(R.GROUPS)]
    fmt = list(FORMATS)[i % len(FORMATS)]
    schemas = [s for s in SCHEMAS.values() if s.held == (held == "schema")]
    schema = rng.choice(schemas)
    lo, hi = world.PROBE_ROWS if held == "size" else (2, 5)
    rows = min(rng.randint(lo, hi), schema.most_rows)
    if held == "size" and rows < lo:
        return None
    columns = world.PROBE_COLUMNS if held == "size" else rng.randint(2, 4)
    table = world.draw(rng, schema.id, rows, columns + (schema.id in TEXT_COLUMN), held == "names")
    if table.shape not in FORMATS[fmt].holds or table.commas and fmt in R.LIST_LIKE:
        return None
    f = FORMATS[fmt]
    style = rng.choice(f.styles)
    order = list(range(len(table.columns)))
    if fmt in ("json", "yaml") and rng.random() < 0.3:
        rng.shuffle(order)
    plan = [rng.choice(SINGLE)] if rng.random() < 0.75 else list(rng.choice(CHAINS))
    if held == "cell":
        cell = [k for k, g in world.HELD["cells"] if g == fmt and k in KIND]
        if not cell:
            return None
        plan = [cell[0]]
    elif any((KIND.get(p), fmt) in CELLS for p in plan):
        return None
    if "add_text" in plan:
        if fmt not in NAMED or (fmt, style) in write.NAMELESS:
            return None
        key = TEXT_COLUMN.get(schema.id)
        if key not in table.columns or table.columns.index(key) == 0:
            return None
        order = [c for c in order if table.columns[c] != key]
        if order[0] != 0:
            return None             # its sentences name each row by the key, which must come first
    english = fmt in ("csv", "tsv") and rng.random() < world.DATA["english_headers"]
    t = Transform(table, fmt, style, english, rng.randrange(-4, 8), rng.randrange(3),
                  rng.random() < 0.3, tuple(order), (), rng.random() < 0.5,
                  where, held)
    # the ops are drawn on the sheet as the uk record shows it: places and
    # kinds of columns are the same in every language
    from nsm.core.realize import Language
    lang = Language.load("uk")
    sheet, told, ways = sheet_of(lang, t)
    if sheet is None:
        return None
    ops = []
    for name in plan:
        found = options(lang, sheet, name, fmt, style, ways, schema.id) if name != "add_text" else [Op("add_text")]
        if not found:
            return None
        op = replace(rng.choice(found), wording=rng.randrange(1 << 16))
        ops.append(op)
        sheet = apply(lang, sheet, op, extra_of(lang, sheet, op, ways, hidden_of(lang, t, told)))
    return replace(t, ops=tuple(ops))


def made() -> list[Transform]:
    out, i = [], 0
    while len(out) < RECORDS:
        r = _draw(i)
        if r is not None:
            out.append(r)
        i += 1
    return out


def names_of(lang, t: Transform, told: Told) -> list[str]:
    f = FORMATS[t.fmt]
    return list(told.keys) if f.data and t.fmt not in ("csv", "tsv") or t.english else list(told.headers)


def sheet_of(lang, t: Transform) -> tuple[Sheet | None, Told | None, Ways | None]:
    """The table as the record's input shows it, and how it names things.
    A list whose lines name no column names them in its lead, in small
    letters where the language writes them so."""
    told = world.told(lang, t.table)
    if told is None:
        return None, None, None
    names = names_of(lang, t, told)
    if (t.fmt, t.style) in write.NAMELESS and lang.structured.get("lower"):
        names = [n.lower() for n in names]
    sheet = Sheet(tuple(told.keys[c] for c in t.order), tuple(names[c] for c in t.order),
                  tuple(tuple(r[c] for c in t.order) for r in told.rows))
    ways = Ways(t.fmt in ("json", "yaml"), names == list(told.keys), FORMATS[t.fmt].data)
    return sheet, told, ways


def hidden_of(lang, t: Transform, told: Told) -> tuple | None:
    key = TEXT_COLUMN.get(t.table.schema)
    if key not in t.table.columns or t.table.columns.index(key) in t.order:
        return None
    c = t.table.columns.index(key)
    return key, [r[c] for r in told.rows]


def written(lang, t: Transform, sheet: Sheet, told: Told, style: str, title: str) -> str:
    view = Told(sheet.keys, sheet.names, sheet.rows, told.yes, told.no)
    return write.write(t.fmt, style, view, list(sheet.names), title)


def answer_style_of(fmt: str, op: Op, style: str) -> str:
    """The style the answer is written in: the input's, but for `align`."""
    if op.op == "align":
        return "right" if fmt == "fixed" else ("aligned" if op.down else "padded")
    return style


def list_first(t: Transform, sheet: Sheet) -> bool:
    """A YAML list one item a line under a record's first key, which
    `yamlio` does not read: such a record is not drawn."""
    return t.fmt == "yaml" and t.style == "block_lists" and isinstance(sheet.rows[0][0].data, list)


def render(lang, t: Transform) -> str | None:
    """The record in the language; None where its words cannot tell it,
    an operation drawn does not hold in it, or it goes over the cap."""
    sheet, told, ways = sheet_of(lang, t)
    if sheet is None:
        return None
    w = lang.structured
    own = w["schemas"][t.table.schema]
    title = R.pick(own["title"], t.draw)
    f = FORMATS[t.fmt]
    body = written(lang, t, sheet, told, t.style, title)
    data = R.presented(lang, t.table.schema, t.fmt, t.style, t.lead, t.fence, t.draw, list(sheet.names), body)
    hidden = hidden_of(lang, t, told)
    first = sheet
    asked, style = [], t.style
    for op in t.ops:
        if op.op != "add_text" and replace(op, wording=0) not in options(
                lang, sheet, op.op, t.fmt, style, ways, t.table.schema):
            return None
        extra = extra_of(lang, sheet, op, ways, hidden)
        if op.op == "add_text":
            facts = facts_line(lang, sheet, *hidden)
            if facts is None:
                return None
            data = [facts, *data]
        if op.op == "rename" and not extra.get("name"):
            return None
        said = requests(lang, sheet, op, ways, extra)
        asked.append(said[op.wording % len(said)])
        style = answer_style_of(t.fmt, op, style)
        sheet = apply(lang, sheet, op, extra)
    if not sheet.rows or list_first(t, first) or list_first(t, sheet):
        return None
    answer = written(lang, t, sheet, told, style, title)
    request = "> " + " ".join(asked)
    block = [f"< ```{f.fence if t.tagged else ''}", *answer.split("\n"), "```"]
    lines = [request, *data, *block] if t.before else [*data, request, *block]
    text = "\n".join(lines)
    return text if world.fits(text) else None
