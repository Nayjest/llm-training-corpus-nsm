"""The check of the structured records whose answer is a block of data:
`transform` (the same format, changed as asked) and `convert` (the same
rows in another format).

The input and the answer are read by `nsm.structured_read`. The request
is found among every request the language says of the table read back
(`transform.requests`, the frames of its structured.yaml), one or two in
a row. The operations are applied here, by code of this module, not the
generator's: rows sorted by the alphabet of `words.alphabet`, columns
dropped, kept, renamed or added. The answer must hold the result, names
and rows in order, in the input's format and style: re-written by this
module's own renderers where the format has one (a Markdown table,
aligned text, JSON, CSV and TSV), the same markers elsewhere. A
conversion's request is found among every one the language makes of the
input, to every format that holds its shape, in its default style or one
the request names; the answer must hold the same names and rows in the
target written so.
"""

from __future__ import annotations

import csv
import io
import json
import re

from nsm import chat
from nsm import structured_read as sr
from nsm.core.structured import read as R
from nsm.core.structured import transform as T
from nsm.core.structured.world import CAP, FORMATS, SCHEMAS, Cell, header

RENDERED = ("md_table", "fixed", "json", "csv", "tsv")


# --- the table as read ----------------------------------------------------------

def typed(lang, v, fmt: str):
    """A cell as a value: digits a number, a yes-no a bool."""
    if not isinstance(v, str):
        return v
    if re.fullmatch(r"-?\d+", v):
        return int(v)
    if FORMATS[fmt].data and v in ("true", "false"):
        return v == "true"
    values = lang.structured["values"]
    if not FORMATS[fmt].data and v in (values["yes"], values["no"]):
        return v == values["yes"]
    return v


def mappings(lang, names: list[str], fmt: str) -> list[tuple[str, list[str]]]:
    """The schemas whose columns the names are, in any order, the key
    among them: (schema, identifiers)."""
    w = lang.structured
    out = []
    for s in SCHEMAS.values():
        ids = {c.id: c.id for c in s.columns} if FORMATS[fmt].data else {}
        for c in s.columns:
            h = header(w, s.id, c.id)
            ids[h] = c.id
            ids[h.lower()] = c.id
        mapped = [s.key if n == "" else ids.get(n) for n in names]
        if None not in mapped and len(set(mapped)) == len(mapped) and s.key in mapped:
            out.append((s.id, mapped))
    return out


def style_of(fmt: str, lines: list[str]) -> str:
    """The markers of a format that has no renderer here."""
    first = lines[0]
    if fmt == "md_list":
        nested = any(line.startswith("  ") for line in lines)
        return ("star" if first.startswith("* ") else "dash") + ("_nested" if nested else "")
    if fmt == "md_numbered":
        return "paren" if re.match(r"^\d+\) ", first) else "dot"
    if fmt == "html_list":
        return first.strip("<>")
    if fmt == "md_headings":
        return "titled" if first.startswith("# ") else "plain"
    if fmt == "yaml":
        return "block_lists" if any(re.match(r"^ *- ", line) and not line.startswith("- ")
                                    for line in lines) else "inline_lists"
    return ""


def human(lang, v) -> str:
    if isinstance(v, bool):
        return lang.structured["values"]["yes" if v else "no"]
    return ", ".join(v) if isinstance(v, list) else str(v)


def plain(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def numeric(rows: list[list], c: int) -> bool:
    return all(isinstance(r[c], int) and not isinstance(r[c], bool) for r in rows)


def rendered(lang, fmt: str, style: str, names: list[str], rows: list[list]) -> str:
    """The table written in a format that has a renderer here."""
    if fmt in ("csv", "tsv"):
        buf = io.StringIO()
        out = csv.writer(buf, delimiter="\t" if fmt == "tsv" else ";" if style == "semicolon" else ",",
                         lineterminator="\n")
        out.writerow(names)
        out.writerows([plain(v) for v in r] for r in rows)
        return buf.getvalue().rstrip("\n")
    if fmt == "json":
        objs = [dict(zip(names, r)) for r in rows]
        value = objs[0] if len(objs) == 1 else objs
        if style == "pretty":
            return json.dumps(value, ensure_ascii=False, indent=2)
        if style == "one_line" or len(objs) == 1:
            return json.dumps(value, ensure_ascii=False)
        return "[\n" + ",\n".join("  " + json.dumps(o, ensure_ascii=False) for o in objs) + "\n]"
    cells = [list(names)] + [[human(lang, v) for v in r] for r in rows]
    nums = [numeric(rows, c) for c in range(len(names))]
    widths = [max(len(r[c]) for r in cells) for c in range(len(names))]
    if fmt == "fixed":
        return "\n".join("  ".join(v.rjust(w) if style == "right" and n else v.ljust(w)
                                   for v, w, n in zip(r, widths, nums)).rstrip() for r in cells)
    if style in ("compact", "colons"):
        rule = ["---:" if n else ":---" for n in nums] if style == "colons" else ["---"] * len(names)
        body = ["| " + " | ".join(r) + " |" for r in cells]
        return "\n".join([body[0], "|" + "|".join(rule) + "|", *body[1:]])
    right = [style == "aligned" and n for n in nums]
    body = ["| " + " | ".join(v.rjust(w) if r else v.ljust(w) for v, w, r in zip(row, widths, right)) + " |"
            for row in cells]
    rule = "|" + "|".join("-" * (w + 1) + ":" if r else "-" * (w + 2) for w, r in zip(widths, right)) + "|"
    return "\n".join([body[0], rule, *body[1:]])


def styles(lang, fmt: str, lines: list[str], names: list[str], rows: list[list]) -> list[str]:
    """The styles the text is written in."""
    if fmt in RENDERED:
        return [s for s in FORMATS[fmt].styles if rendered(lang, fmt, s, names, rows) == "\n".join(lines)]
    return [style_of(fmt, lines)]


def table_of(lang, lines: list[str], named: list[str]) -> tuple:
    """(format, names, typed rows) of data lines."""
    d = sr.read(lines)
    names = d.names
    rows = d.rows
    if d.fmt in ("md_list", "md_numbered", "html_list") and not d.names:
        if not named:
            raise sr.Unread("a list whose lines name no column, and no lead that names them")
        names = named
        rows = [sr.cells(line, len(named)) for line in rows]
    return d.fmt, names, [[typed(lang, v, d.fmt) for v in r] for r in rows]


# --- the operations, applied here -----------------------------------------------

def alphabet(lang, v):
    """A word's letters by the language's alphabet; a number by its value;
    None for what cannot be sorted so."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return (0, v)
    if not isinstance(v, str):
        return None
    abc, same = lang.words["alphabet"], lang.words.get("same", {})
    out = []
    for c in v.lower():
        c = same.get(c, c)
        if c in abc:
            out.append(abc.index(c))
        elif c.isalpha():
            return None
    return (1, tuple(out))


def applied(lang, names: list[str], keys: list[str], rows: list[list], op: T.Op, extra: dict):
    names, keys, rows = list(names), list(keys), [list(r) for r in rows]
    if op.op == "sort_rows":
        rows = sorted(rows, key=lambda r: alphabet(lang, r[op.columns[0]]), reverse=op.down)
    elif op.op == "sort_keys":
        order = sorted(range(len(keys)), key=lambda i: keys[i])
        names, keys, rows = [names[i] for i in order], [keys[i] for i in order], [[r[i] for i in order] for r in rows]
    elif op.op in ("add_total", "add_text"):
        names.append(extra["name"])
        keys.append(extra["key"])
        if op.op == "add_total":
            p, k = keys.index("price"), keys.index("count")
            rows = [r + [r[p] * r[k]] for r in rows]
        else:
            rows = [r + [c.data] for r, c in zip(rows, extra["cells"])]
    elif op.op == "drop":
        keep = [i for i in range(len(names)) if i not in op.columns]
        names, keys, rows = [names[i] for i in keep], [keys[i] for i in keep], [[r[i] for i in keep] for r in rows]
    elif op.op == "rename":
        names[op.columns[0]] = extra["name"]
    elif op.op == "select":
        names, keys = [names[i] for i in op.columns], [keys[i] for i in op.columns]
        rows = [[r[i] for i in op.columns] for r in rows]
    elif op.op == "filter":
        c = op.columns[0]
        if op.test == "equal":
            value = rows[op.row][c]
            rows = [r for r in rows if r[c] == value]
        elif op.test == "more":
            rows = [r for r in rows if r[c] > op.n]
        else:
            rows = [r for r in rows if r[c] < op.n]
    return names, keys, rows


def sheet(names, keys, rows) -> T.Sheet:
    return T.Sheet(tuple(keys), tuple(names), tuple(tuple(Cell(v, {}) for v in r) for r in rows))


def singles(lang, names, keys, rows, fmt, style, ways, schema, hidden) -> dict[str, list]:
    """Every single request the language says of this table → its
    operation and what it adds."""
    s = sheet(names, keys, rows)
    out: dict[str, list] = {}
    for kind in T.SINGLE:
        if kind == "add_text":
            ops = [T.Op("add_text")] if hidden and hidden[0] not in keys else []
        else:
            ops = T.options(lang, s, kind, fmt, style, ways, schema)
        for op in ops:
            extra = T.extra_of(lang, s, op, ways, hidden)
            for text in T.requests(lang, s, op, ways, extra):
                out.setdefault(text, []).append((op, extra))
    return out


def facts(lang, line: str, keys_shown: list[str]) -> tuple[str, list[Cell]] | None:
    """The column the sentences before the data give, one a row: each
    sentence is the language's own of a row's key and a city."""
    from nsm.core.realize import Language          # the cities' forms of the language
    for key, frame in lang.structured["transform"]["facts"].items():
        cities = Language.load(lang.code).geography["cities"]
        said = {}
        for row in keys_shown:
            for forms in cities.values():
                text = R.say(lang, frame.replace("{row}", row).replace("{value:in}", forms["in"]))
                said[text] = (row, forms["nom"])
        found = {}
        rest = line
        while rest:
            m = next((t for t in said if rest.startswith(t)), None)
            if m is None:
                break
            row, city = said[m]
            found[row] = city
            rest = rest[len(m):].lstrip(" ")
        if not rest and set(found) == set(keys_shown):
            return key, [Cell(found[row], {}) for row in keys_shown]
    return None


def problems(lang, text: str) -> list[str]:
    """What is wrong with one transform record, read from its text alone."""
    from nsm.structured_check import lead_of
    lines = text.split("\n")
    bad = [f"«{line}»: an empty line or a space at its end" for line in lines
           if not line.strip() or line != line.rstrip()]
    if len(text) > CAP:
        bad.append(f"{len(text)} characters, over the cap of {CAP}")
    spans = chat.answer_spans(lines)
    asks = [i for i, line in enumerate(lines) if line.startswith("> ")]
    if len(spans) != 1 or len(asks) != 1 or spans[0][1] != len(lines):
        return bad + ["not one request and one block answer"]
    start, end = spans[0]
    block = lines[start:end]
    tag = block[0][2:][3:]
    answer = block[1:-1]
    data = [line for i, line in enumerate(lines[:start]) if i != asks[0]]
    hidden = None
    names_line = None
    if data and lead_of(lang, data[0]) is None and not data[0].startswith(("|", "<", "`", "[", "{", "-", "*", "#")) \
            and "\t" not in data[0] and data[0].endswith(".") and len(data) > 1:
        names_line = data[0]
        data = data[1:]
    lead = lead_of(lang, data[0])
    named = lead[1] if lead else []
    data, _ = sr.unfenced(data[1:] if lead else data)
    request = lines[asks[0]][2:]
    if not names_line:
        try:
            fmt = sr.read(data).fmt
        except sr.Unread as e:
            from nsm.structured_text import read_text
            told = read_text(lang, data) if lead is None else None
            if told is None:
                return bad + [f"the data does not read: {e}"]
            found = text_problems(lang, request, told, answer, tag)
            return bad + (found if found is not None else
                          [f"«{request}» is no request the language makes of this text"])
        converted = convert_problems(lang, request, fmt, data, answer, tag, named)
        if converted is not None:
            return bad + converted
    try:
        fmt, names, rows = table_of(lang, data, named)
        afmt, anames, arows = table_of(lang, answer, named)
    except sr.Unread as e:
        return bad + [f"the data does not read: {e}"]
    if tag and tag != FORMATS[fmt].fence:
        bad.append(f"an answer fenced as {tag} for {fmt}")
    if afmt != fmt:
        return bad + [f"the answer is {afmt}, the input {fmt}"]
    style = styles(lang, fmt, data, names, rows)
    if not style:
        return bad + ["the input is in no style of its format"]
    found = []
    for schema, keys in mappings(lang, names, fmt):
        ways = T.Ways(fmt in ("json", "yaml"), names == keys, FORMATS[fmt].data)
        if names_line:
            hidden = facts(lang, names_line, [str(r[keys.index(SCHEMAS[schema].key)]) for r in rows])
            if hidden is None:
                continue
        found += plans(lang, request, names, keys, rows, fmt, style[0], ways, schema, hidden)
    if not found:
        return bad + [f"«{request}» is no request the language makes of this table"]
    results = []
    for (n, k, r, st) in found:
        if (n, r) == (anames, arows) and (fmt not in RENDERED or rendered(lang, fmt, st, n, r) == "\n".join(answer)) \
                and (fmt in RENDERED or style_of(fmt, answer) == style[0]):
            return bad
        results.append((n, r))
    return bad + [f"«{request}» answered with {anames} {arows}, the rows give {results[0]}"]


def plans(lang, request, names, keys, rows, fmt, style, ways, schema, hidden) -> list[tuple]:
    """(names, keys, rows, style) of each reading of the request: one
    operation, or two of `transform.CHAINS` in a row."""
    out = []
    first = singles(lang, names, keys, rows, fmt, style, ways, schema, hidden)
    for op, extra in first.get(request, ()):
        out.append((*applied(lang, names, keys, rows, op, extra), T.answer_style_of(fmt, op, style)))
    for m in re.finditer(r"[.!»”“] (?=\S)", request):
        a, b = request[:m.start() + 1], request[m.end():]
        for op, extra in first.get(a, ()):
            n, k, r = applied(lang, names, keys, rows, op, extra)
            st = T.answer_style_of(fmt, op, style)
            for op2, extra2 in singles(lang, n, k, r, fmt, st, ways, schema, hidden).get(b, ()):
                if (op.op, op2.op) in T.CHAINS:
                    out.append((*applied(lang, n, k, r, op2, extra2), T.answer_style_of(fmt, op2, st)))
    return out


# --- convert ----------------------------------------------------------------------

def quoted_names(lang, request: str) -> list[str]:
    """The names a request gives in the language's quotes: «item», “count”."""
    q = lang.structured["transform"]["quote"]
    a, b = q.split("{}")
    # English puts a comma or a stop inside the quotes: “name,” “age.”
    return re.findall(re.escape(a) + r"([a-z_]+)[,.]?" + re.escape(b), request)


def listed(rows: list[list], keys: list[str], schema: str) -> list[list]:
    """A list value a human format writes «Оля, Тарас» as the list it is."""
    s = SCHEMAS[schema]
    kinds = [s.column(k).kind for k in keys]
    return [[v.split(", ") if k == "people" and isinstance(v, str) else v for v, k in zip(r, kinds)]
            for r in rows]


def line_of(lang, row: list) -> str:
    """A row as a list's line: «хліб — 2», «Оля, 34, Львів»."""
    cells = [human(lang, v) for v in row]
    return " — ".join(cells) if len(cells) == 2 else ", ".join(cells)


def convert_problems(lang, request: str, fmt: str, data: list[str], answer: list[str], tag: str,
                     named: list[str]) -> list[str] | None:
    """What is wrong with a convert record; None where the request is
    no conversion of the data."""
    from nsm.core.structured import convert as V
    given = quoted_names(lang, request)
    for style in FORMATS[fmt].styles:
        try:
            d = sr.read(data)
        except sr.Unread:
            return None
        if d.fmt != fmt:
            return None
        if fmt in RENDERED or not V.unnamed(fmt, style):
            names = d.names
            rows = [[typed(lang, v, fmt) for v in r] for r in d.rows]
        else:
            names = given or []
            rows = d.rows if d.names else [[line] for line in d.rows]
            if names and not d.names:
                try:
                    rows = [sr.cells(r[0], len(names)) for r in rows]
                except sr.Unread:
                    continue
            elif names and d.names:
                if len(names) != len(d.names):
                    continue
            rows = [[typed(lang, v, fmt) for v in r] for r in rows]
        if fmt in RENDERED and style not in styles(lang, fmt, data, names, rows):
            continue
        if fmt not in RENDERED and style_of(fmt, data) not in ("", style):
            continue
        shape = "lists" if any(isinstance(v, list) for r in rows for v in r) else \
            "one" if len(rows) == 1 else "rows"
        for target in FORMATS:
            if target == fmt or (fmt, target) not in V.pairs(shape) and shape != "rows":
                continue
            for flag, tstyle in [(False, FORMATS[target].styles[0]),
                                 *[(True, s) for s in V.NAMED_STYLES.get(target, ())]]:
                if request not in V.requests(lang, fmt, style, target, tstyle, flag, names):
                    continue
                if V.nameless(target, tstyle):
                    lines = [r[0] if len(r) == 1 else line_of(lang, r) for r in rows]
                    return lines_problems(lang, target, tstyle, tag, answer, lines)
                for schema, keys in mappings(lang, names, "json"):
                    if keys == names:
                        return answer_problems(lang, target, tstyle, tag, answer, names,
                                               listed(rows, keys, schema), schema)
                return [f"no schema has the columns {names}"]
    return None


def lines_problems(lang, target, tstyle, tag, answer, lines) -> list[str]:
    """A list whose lines name no column: each line the row's own."""
    if tag and tag != FORMATS[target].fence:
        return [f"an answer fenced as {tag} for {target}"]
    try:
        d = sr.read(answer)
    except sr.Unread as e:
        return [f"the answer does not read: {e}"]
    if d.fmt != target or d.names:
        return [f"the answer is {d.fmt}, the request asks {target}"]
    if d.rows != lines:
        return [f"the answer's lines {d.rows}, the input's {lines}"]
    if style_of(target, answer) != tstyle:
        return [f"the answer is {style_of(target, answer)}, not {tstyle}"]
    return []


def answer_problems(lang, target, tstyle, tag, answer, names, values, schema) -> list[str]:
    if tag and tag != FORMATS[target].fence:
        return [f"an answer fenced as {tag} for {target}"]
    try:
        d = sr.read_as(target, answer)
    except sr.Unread as e:
        return [f"the answer does not read: {e}"]
    afmt, anames, arows = d.fmt, d.names, [[typed(lang, v, target) for v in r] for r in d.rows]
    if afmt != target:
        return [f"the answer is {afmt}, the request asks {target}"]
    if not anames or anames[0] == "":
        anames = names[:1] + anames[1:] if anames else names
    arows = listed(arows, names, schema)
    if (anames, arows) != (names, values):
        return [f"the answer holds {anames} {arows}, the input {names} {values}"]
    if target in RENDERED and rendered(lang, target, tstyle, names, values) != "\n".join(answer):
        return [f"the answer is not {target} written {tstyle}"]
    if target not in RENDERED and style_of(target, answer) not in ("", tstyle):
        return [f"the answer is {style_of(target, answer)}, not {tstyle}"]
    return []


def text_problems(lang, request: str, told, answer: list[str], tag: str) -> list[str] | None:
    """A conversion of people told in sentences: the request names their
    columns (or a list whose lines name none), the answer holds the rows
    the text tells, in the target and its default style."""
    from nsm.core.structured import convert as V
    given = quoted_names(lang, request)
    for target in FORMATS:
        if "rows" not in FORMATS[target].holds:
            continue
        tstyle = FORMATS[target].styles[0]
        names = given if given else told.names
        if request not in V.requests(lang, "text", "", target, tstyle, False, names):
            continue
        if V.nameless(target, tstyle):
            return lines_problems(lang, target, tstyle, tag, answer,
                                  [line_of(lang, r) for r in told.rows])
        if names != told.names:
            return [f"the request names {names}, the text tells {told.names}"]
        return answer_problems(lang, target, tstyle, tag, answer, names, told.rows, "people")
    return None
