"""One writer per format of schemas.yaml, in each of its styles.

A writer takes the names of the columns (English identifiers or the
language's headers, as the record draws them), the rows of cells and a
style, and gives the text. JSON, YAML, CSV and TSV write a yes-no as
`true` or `false`; the human formats in the language's words («так»).
No line ends with a space, no line is empty, and no line starts with
`> ` or `< ` (§2.4): the corpus format's rules.

The validator reads these texts with readers of its own
(nsm/structured_read.py), never with this module.
"""

from __future__ import annotations

import csv
import html
import io
import json

from nsm.core import yamlio
from nsm.core.structured.world import Told

# styles whose lines name no column: a record says them in its lead
NAMELESS = {("md_list", "dash"), ("md_list", "star"), ("md_numbered", "dot"),
            ("md_numbered", "paren"), ("html_list", "ul"), ("html_list", "ol")}


def data(cell) -> object:
    return cell.data


def _numeric(t: Told, i: int) -> bool:
    return all(isinstance(r[i].data, int) and not isinstance(r[i].data, bool) for r in t.rows)


def _texts(t: Told) -> list[list[str]]:
    return [[t.human(c) for c in row] for row in t.rows]


def _line(t: Told, row) -> str:
    """A row on one line, its values alone: «Оля, 34, Львів»; a key and
    one value «хліб — 2»."""
    cells = [t.human(c) for c in row]
    return f"{cells[0]} — {cells[1]}" if len(cells) == 2 else ", ".join(cells)


def md_table(t: Told, names: list[str], style: str) -> str:
    cells = [names] + _texts(t)
    nums = [_numeric(t, i) for i in range(len(names))]
    if style in ("compact", "colons"):
        rule = {"compact": ["---"] * len(names),
                "colons": ["---:" if n else ":---" for n in nums]}[style]
        lines = ["| " + " | ".join(r) + " |" for r in cells]
        return "\n".join([lines[0], "|" + "|".join(rule) + "|", *lines[1:]])
    widths = [max(len(r[i]) for r in cells) for i in range(len(names))]
    right = [style == "aligned" and n for n in nums]
    lines = ["| " + " | ".join(c.rjust(w) if r else c.ljust(w)
                               for c, w, r in zip(row, widths, right)) + " |" for row in cells]
    rule = "|" + "|".join("-" * (w + 1) + ":" if r else "-" * (w + 2)
                          for w, r in zip(widths, right)) + "|"
    return "\n".join([lines[0], rule, *lines[1:]])


def md_list(t: Told, names: list[str], style: str) -> str:
    mark = "* " if style.startswith("star") else "- "
    if not style.endswith("nested"):
        return "\n".join(mark + _line(t, row) for row in t.rows)
    out = []
    for row in t.rows:
        out.append(mark + t.human(row[0]))
        out += [f"  {mark}{n}: {t.human(c)}" for n, c in zip(names[1:], row[1:])]
    return "\n".join(out)


def md_numbered(t: Told, names: list[str], style: str) -> str:
    end = ". " if style == "dot" else ") "
    return "\n".join(f"{i}{end}{_line(t, row)}" for i, row in enumerate(t.rows, 1))


def md_headings(t: Told, names: list[str], style: str, title: str = "") -> str:
    out = [f"# {title}"] if style == "titled" and title else []
    for row in t.rows:
        out.append(f"## {t.human(row[0])}")
        out += [f"- {n}: {t.human(c)}" for n, c in zip(names[1:], row[1:])]
    return "\n".join(out)


def _plain(v) -> str:
    """A cell of CSV or TSV: a yes-no as `true`, a number as digits."""
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def separated(t: Told, names: list[str], sep: str) -> str:
    buf = io.StringIO()
    out = csv.writer(buf, delimiter=sep, lineterminator="\n")
    out.writerow(names)
    out.writerows([_plain(c.data) for c in row] for row in t.rows)
    return buf.getvalue().rstrip("\n")


def csv_(t: Told, names: list[str], style: str) -> str:
    return separated(t, names, ";" if style == "semicolon" else ",")


def tsv(t: Told, names: list[str], style: str) -> str:
    return separated(t, names, "\t")


def objects(t: Told, names: list[str]) -> list[dict]:
    return [dict(zip(names, (c.data for c in row))) for row in t.rows]


def json_(t: Told, names: list[str], style: str) -> str:
    """A list of objects, one a line, pretty or all on one line; one
    object for one row."""
    objs = objects(t, names)
    value = objs[0] if len(objs) == 1 else objs
    if style == "pretty":
        return json.dumps(value, ensure_ascii=False, indent=2)
    if style == "one_line" or len(objs) == 1:
        return json.dumps(value, ensure_ascii=False)
    return "[\n" + ",\n".join("  " + json.dumps(o, ensure_ascii=False) for o in objs) + "\n]"


def yaml(t: Told, names: list[str], style: str) -> str:
    """A list of mappings, or one mapping for one row; a list value
    inline (`[Оля, Тарас]`) or, `block_lists`, one item a line."""
    one = len(t.rows) == 1
    out = []
    for row in t.rows:
        for i, (n, c) in enumerate(zip(names, row)):
            lead = "" if one else ("- " if i == 0 else "  ")
            inner = "" if one else "  "
            if isinstance(c.data, list) and style == "block_lists":
                out.append(f"{lead}{n}:")
                out += [f"{inner}  - {yamlio.scalar(v)}" for v in c.data]
            else:
                out.append(f"{lead}{n}: {yamlio.scalar(c.data)}")
    return "\n".join(out)


def kv(t: Told, names: list[str], style: str) -> str:
    blocks = ["\n".join(f"{n}: {t.human(c)}" for n, c in zip(names, row)) for row in t.rows]
    return "\n---\n".join(blocks)


def fixed(t: Told, names: list[str], style: str) -> str:
    """Columns padded with spaces, two between them, no rules; numbers
    to the right or the left; no space at a line's end."""
    cells = [names] + _texts(t)
    widths = [max(len(r[i]) for r in cells) for i in range(len(names))]
    right = [style == "right" and _numeric(t, i) for i in range(len(names))]
    return "\n".join("  ".join(c.rjust(w) if r else c.ljust(w)
                               for c, w, r in zip(row, widths, right)).rstrip() for row in cells)


def _h(text: str) -> str:
    return html.escape(text, quote=False)


def html_table(t: Told, names: list[str], style: str) -> str:
    head = "<tr>" + "".join(f"<th>{_h(n)}</th>" for n in names) + "</tr>"
    rows = ["<tr>" + "".join(f"<td>{_h(c)}</td>" for c in r) + "</tr>" for r in _texts(t)]
    return "\n".join(["<table>", head, *rows, "</table>"])


def html_list(t: Told, names: list[str], style: str) -> str:
    return "\n".join([f"<{style}>", *(f"<li>{_h(_line(t, row))}</li>" for row in t.rows),
                      f"</{style}>"])


WRITERS = {"md_table": md_table, "md_list": md_list, "md_numbered": md_numbered,
           "md_headings": md_headings, "csv": csv_, "tsv": tsv, "json": json_, "yaml": yaml,
           "kv": kv, "fixed": fixed, "html_table": html_table, "html_list": html_list}


def write(fmt: str, style: str, t: Told, names: list[str], title: str = "") -> str:
    """The table in a format and style, its columns called `names`."""
    if fmt == "md_headings":
        return md_headings(t, names, style, title)
    return WRITERS[fmt](t, names, style)
