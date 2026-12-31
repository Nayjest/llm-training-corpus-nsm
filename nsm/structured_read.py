"""The validator's readers of the structured records' formats: the text
of a table, a list, a file, read back into its columns and rows with the
standard library and `yamlio` alone (docs/proposals/formats.md §5).

The generator never imports this module, and this module never imports
the writers: a writer's bug does not hide behind a reader made of the
same code. Each reader takes the data's lines (a fence taken off) and
gives a `Data`, or raises `Unread` with what is wrong.

| format | reader |
|---|---|
| json | `json.loads`, keys in their order, a key given twice refused |
| csv, tsv | `csv.reader` with the separator the header uses |
| yaml | `yamlio.loads`, after a strict check of the indent |
| html_table, html_list | `html.parser` with a stack of open tags |
| md_table | cells between `|`, a second line of `-`, `:` and `|` |
| md_list, md_numbered, md_headings | the markers and two-space nesting |
| kv | `key: value` lines, records apart at `---` |
| fixed | columns where the header has two spaces or more |
"""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

from nsm.core import yamlio

FENCE = re.compile(r"^```(\w*)$")
KEY = re.compile(r"^[a-z_]+$")
NUMBERED = re.compile(r"^(\d+)([.)]) (.*)$")


class Unread(ValueError):
    """The text is not of the format, or breaks it."""


@dataclass
class Data:
    fmt: str
    names: list[str]                    # the columns as the data names them
    rows: list[list[object]]            # str, or JSON's and YAML's int, bool and list
    style: str = ""
    lines: list[str] = field(default_factory=list)


def unfenced(lines: list[str]) -> tuple[list[str], str | None]:
    """The data inside a fence, and its tag ("" a plain fence, None no fence)."""
    if len(lines) >= 2 and FENCE.match(lines[0]) and lines[-1] == "```":
        return lines[1:-1], FENCE.match(lines[0]).group(1)
    return lines, None


def _pairs(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise Unread("a key given twice")
    return dict(pairs)


def read_json(lines: list[str]) -> Data:
    try:
        value = json.loads("\n".join(lines), object_pairs_hook=_pairs)
    except json.JSONDecodeError as e:
        raise Unread(str(e)) from e
    objs = value if isinstance(value, list) else [value]
    if not objs or not all(isinstance(o, dict) for o in objs):
        raise Unread("not objects")
    names = list(objs[0])
    if any(list(o) != names for o in objs):
        raise Unread("objects with other keys")
    style = "one_line" if len(lines) == 1 else "lines" if all(
        line.startswith("  {") for line in lines[1:-1]) else "pretty"
    return Data("json", names, [list(o.values()) for o in objs], style)


def indent_ok(lines: list[str]) -> None:
    """YAML's indent: a step of two spaces, each sibling at its depth.
    yamlio itself reads three spaces as one step, so this comes first."""
    for n, line in enumerate(lines, 1):
        spaces = len(line) - len(line.lstrip(" "))
        if spaces % 2:
            raise Unread(f"line {n}: an indent of {spaces} spaces")


def read_yaml(lines: list[str]) -> Data:
    indent_ok(lines)
    one = not lines[0].startswith("- ")
    body = ["- " + lines[0], *("  " + line for line in lines[1:])] if one else lines
    keys = [re.match(r"^(?:- |  )?([^ :][^:]*):(?: |$)", line) for line in body]
    if any(k is None and not line.lstrip().startswith("- ") for k, line in zip(keys, body)):
        raise Unread("a line with no key")
    try:
        objs = yamlio.loads("\n".join(body))
    except Exception as e:                      # yamlio raises what its parser meets
        raise Unread(str(e)) from e
    if not objs or not all(isinstance(o, dict) for o in objs):
        raise Unread("not mappings")
    names = list(objs[0])
    if any(list(o) != names for o in objs) or not all(KEY.match(k) for k in names):
        raise Unread("mappings with other keys")
    return Data("yaml", names, [list(o.values()) for o in objs])


def read_separated(lines: list[str]) -> Data:
    head = lines[0]
    sep = "\t" if "\t" in head else ";" if head.count(";") > head.count(",") else ","
    try:                        # strict: a quote opened and never closed does not read
        rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=sep, strict=True))
    except csv.Error as e:
        raise Unread(f"CSV: {e}") from e
    if len(rows) < 2 or len(rows[0]) < 2:
        raise Unread("no rows")
    width = len(rows[0])
    for n, row in enumerate(rows[1:], 2):
        if len(row) != width:
            raise Unread(f"line {n}: {len(row)} cells, the header {width}")
    fmt = "tsv" if sep == "\t" else "csv"
    return Data(fmt, rows[0], rows[1:], {"\t": "tab", ";": "semicolon", ",": "comma"}[sep])


class _Html(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self.heads: list[str] = []
        self.stack: list[str] = []
        self.outer = ""

    def handle_starttag(self, tag, attrs) -> None:
        if not self.stack:
            self.outer = tag
        self.stack.append(tag)
        if tag in ("tr", "li"):
            self.rows.append([])
        if tag in ("td", "th", "li"):
            self.rows[-1].append("")
            if tag == "th":
                self.heads.append("")

    def handle_endtag(self, tag) -> None:
        if not self.stack or self.stack[-1] != tag:
            raise Unread(f"</{tag}> closes <{self.stack[-1] if self.stack else ''}>")
        self.stack.pop()

    def handle_data(self, data) -> None:
        if self.stack and self.stack[-1] in ("td", "th", "li"):
            self.rows[-1][-1] += data
            if self.stack[-1] == "th":
                self.heads[-1] += data


def read_html(lines: list[str]) -> Data:
    p = _Html()
    p.feed("\n".join(lines))
    p.close()
    if p.stack:
        raise Unread(f"<{p.stack[-1]}> is not closed")
    if p.outer == "table":
        if not p.rows or len(p.rows[0]) != len(p.heads):
            raise Unread("no header row")
        width = len(p.rows[0])
        if any(len(r) != width for r in p.rows):
            raise Unread("a row with another count of cells")
        return Data("html_table", p.rows[0], p.rows[1:])
    if p.outer in ("ul", "ol"):
        return Data("html_list", [], [r[0] for r in p.rows], p.outer)
    raise Unread("no table and no list")


def read_md_table(lines: list[str]) -> Data:
    if len(lines) < 2 or not re.fullmatch(r"\|(?:\s*:?-+:?\s*\|)+", lines[1]):
        raise Unread("the second line is no row of dashes")
    rows = [[c.strip() for c in line.strip()[1:-1].split("|")] for line in lines if line != lines[1]]
    width = len(rows[0])
    for n, row in enumerate(rows[1:], 3):
        if len(row) != width:
            raise Unread(f"line {n}: {len(row)} cells, the header {width}")
    style = "colons" if ":" in lines[1] else "compact" if "| --- |" in lines[1].replace("---", " --- ") \
        and lines[1] == "|" + "|".join(["---"] * width) + "|" else "padded"
    return Data("md_table", rows[0], rows[1:], style)


def read_fixed(lines: list[str]) -> Data:
    rows = [re.split(r" {2,}", line.strip()) for line in lines]
    width = len(rows[0])
    if width < 2 or any(len(r) != width for r in rows):
        raise Unread("columns that do not line up")
    return Data("fixed", rows[0], rows[1:])


def read_kv(lines: list[str]) -> Data:
    blocks, block = [], []
    for line in lines + ["---"]:
        if line == "---":
            blocks.append(block)
            block = []
        elif ": " in line:
            block.append(line.split(": ", 1))
        else:
            raise Unread(f"«{line}» has no «: »")
    names = [k for k, _ in blocks[0]]
    if any([k for k, _ in b] != names for b in blocks):
        raise Unread("records with other keys")
    return Data("kv", names, [[v for _, v in b] for b in blocks])


def read_headed(lines: list[str]) -> Data:
    """Headings `## key` with `- name: value` under them, or a list of
    `- key` with its fields nested two spaces in."""
    fmt = "md_headings" if any(line.startswith("## ") for line in lines) else "md_list"
    names: list[str] = []
    rows: list[list[str]] = []
    for line in lines:
        if line.startswith("# "):
            continue
        if fmt == "md_headings" and line.startswith("## ") or fmt == "md_list" and line[:2] in ("- ", "* "):
            rows.append([line.split(" ", 1)[1]])
            continue
        bullet = line[2:] if fmt == "md_list" and line.startswith("  ") else line
        if not rows or bullet[:2] not in ("- ", "* ") or ": " not in bullet:
            raise Unread(f"«{line}» is no field of a row")
        name, value = bullet[2:].split(": ", 1)
        if len(rows) == 1:
            names.append(name)
        elif len(rows[-1]) > len(names) or names[len(rows[-1]) - 1] != name:
            raise Unread(f"«{name}» out of its place")
        rows[-1].append(value)
    if any(len(r) != len(names) + 1 for r in rows):
        raise Unread("a row with other fields")
    return Data(fmt, ["", *names], rows)


def read_lines(lines: list[str]) -> Data:
    """A list whose lines name no column: `- Оля, 34`, `1) Оля, 34`."""
    if all(NUMBERED.match(line) for line in lines):
        numbers = [int(NUMBERED.match(line).group(1)) for line in lines]
        if numbers != list(range(1, len(lines) + 1)):
            raise Unread("numbers out of order")
        return Data("md_numbered", [], [NUMBERED.match(line).group(3) for line in lines])
    if all(line[:2] in ("- ", "* ") for line in lines):
        return Data("md_list", [], [line[2:] for line in lines])
    raise Unread("no list")


def read_as(fmt: str, lines: list[str]) -> Data:
    """The data read as the format it should be in: one `key: value`
    record and a YAML mapping are the same text."""
    readers = {"json": read_json, "yaml": read_yaml, "csv": read_separated, "tsv": read_separated,
               "html_table": read_html, "html_list": read_html, "md_table": read_md_table,
               "fixed": read_fixed, "kv": read_kv, "md_headings": read_headed}
    if fmt in readers:
        d = readers[fmt](lines)
    else:
        d = read_headed(lines) if any(line.startswith("  ") for line in lines) else read_lines(lines)
    if d.fmt != fmt:
        raise Unread(f"{d.fmt}, not {fmt}")
    return d


def read(lines: list[str]) -> Data:
    """The data of a record, whatever its format: the first that reads it."""
    first = lines[0]
    if "---" in lines:
        return read_kv(lines)
    if first.startswith(("[", "{")):
        return read_json(lines)
    if first.startswith("<"):
        return read_html(lines)
    if first.startswith("|"):
        return read_md_table(lines)
    if first.startswith("#") or any(line.startswith("  ") for line in lines) and first[:2] in ("- ", "* ") \
            and not re.match(r"^- [a-z_]+:(?: |$)", first):
        return read_headed(lines)
    if re.match(r"^(?:- )?[a-z_]+:(?: |$)", first):
        return read_yaml(lines)
    if NUMBERED.match(first) or first[:2] in ("- ", "* "):
        return read_lines(lines)
    if ": " in first and "---" in lines or all(": " in line for line in lines):
        return read_kv(lines)
    if "\t" in first or "," in first or ";" in first and "  " not in first:
        return read_separated(lines)
    return read_fixed(lines)


def cells(line: str, n: int) -> list[str]:
    """A list's line cut into its `n` values: «хліб — 2», «Оля, 34, Львів»."""
    if n == 2:
        parts = line.split(" — ")
    else:
        parts = line.split(", ", n - 1) if n > 1 else [line]
    if len(parts) != n:
        raise Unread(f"«{line}» holds {len(parts)} values, not {n}")
    return parts
