"""Split a message into prose and blocks, for the `blocks` template filter.

A block is text whose lines and spaces carry meaning: a fenced block
(```` ``` ```` to the closing fence of the same length, or to the end),
or a run of lines that are indented or drawn as a table or a board
(cells of one character: `3 X O X`, `. . P .`). An indented run takes
the short line ending in ":" that it hangs from (`if x:`, `else:`), and
a line of code that gives a name a value is a block too (`x = 25`). A
page shows a block in a `<pre>` styled as record text, and prose as it
is. Nothing is marked safe: the template escapes both.

The parts keep every character: their texts joined by "\\n" give the
message back.
"""

from __future__ import annotations

import re
from typing import NamedTuple

FENCE = re.compile(r"(`{3,}|~{3,})")
# a table's line: a Markdown or ASCII table row, a tab between cells,
# two spaces between columns, or a line of JSON or HTML
TABLE = re.compile(r"^\s*(\||\+[-=+]|[{}\]]|\[\s*[\[{\"\]]|</?[a-zA-Z])|\t|\S  +\S")
ASSIGNED = re.compile(r"^[^\W\d]\w* = \S")         # a line of code: число = 25
SEPARATED = re.compile(r"[,;](?! )")


class Part(NamedTuple):
    block: bool
    text: str


def indented(line: str) -> bool:
    return line[:1] in (" ", "\t") and bool(line.strip())


def drawn(line: str) -> bool:
    """Indented, or drawn as a table or a board."""
    cells = line.split(" ")
    return (indented(line) or bool(TABLE.search(line)) or bool(ASSIGNED.match(line))
            or len(cells) >= 3 and all(len(c) == 1 for c in cells) and "=" not in line)


def header(line: str) -> bool:
    """A line an indented run hangs from, as code has it: short, ending in
    ":", and not a sentence, which starts with a capital."""
    return line.endswith(":") and len(line) <= 60 and not line[:1].isupper()


def separated(lines: list[str], i: int) -> bool:
    """A line of comma- or semicolon-separated values: the same count of
    separators with no space after them as the line next to it."""
    def count(line: str) -> tuple[int, int]:
        return len(SEPARATED.findall(line)), line.count(", ") + line.count("; ")

    here = count(lines[i])
    if not here[0] or here[1]:
        return False
    return any(0 <= j < len(lines) and count(lines[j]) == here for j in (i - 1, i + 1))


def split(text: str) -> list[Part]:
    lines = text.split("\n")
    kinds: list[bool] = []
    fence = ""
    for i, line in enumerate(lines):
        opened = FENCE.match(line.lstrip())
        if fence:
            kinds.append(True)
            if line.strip() == fence:
                fence = ""
        elif opened:
            kinds.append(True)
            fence = opened.group(1)
        else:
            kinds.append(drawn(line) or separated(lines, i))
    for i in range(len(lines) - 1):
        if not kinds[i] and indented(lines[i + 1]) and header(lines[i]):
            kinds[i] = True
    parts: list[Part] = []
    for line, block in zip(lines, kinds):
        if parts and parts[-1].block == block:
            parts[-1] = Part(block, parts[-1].text + "\n" + line)
        else:
            parts.append(Part(block, line))
    return parts
