"""Writing and reading the corpus: the same records, the same YAML (`yamlio`).

Multi-line text goes into a `|-` block scalar, so a dialogue reads as a
dialogue rather than as a line full of \n.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from nsm.core import yamlio


@dataclass(frozen=True, slots=True)
class Mark:
    """What the generator knows of a part of a record that its text does
    not say, for training to read (docs/records.md#marks,
    docs/proposals/generator-targets.md); never written to the release.
    `role` is one of two:

    `free`: a span drawn there, not read from anything before it — a
    person's name the first time the text says it, a value a game turns
    around. `line` (from 0) and `at` (its first character in that line)
    place it in the text, `text` is what it says, and `alts` is what
    could have been drawn instead: (form, weight) pairs whose weights sum
    to 1, its own form among them.

    `answer`: the `answer`-th answer line («< …», counted from 0) answers
    what a known shortcut gets wrong — the world where the text says
    otherwise, where the thing is where one believes it to be elsewhere.
    `shortcut` is the shortcut's answer, said as the answer line would
    say it without its «< », or "" where none is said. The word that
    decides the answer is where the two first differ, or its first word
    where `shortcut` is "".

    `family` names what made the mark («name:first», «mind:belief»), for
    counts."""

    role: str
    family: str
    line: int = -1
    at: int = -1
    text: str = ""
    alts: tuple[tuple[str, float], ...] = ()
    answer: int = -1
    shortcut: str = ""


def free(family: str, line: int, at: int, text: str, alts) -> Mark:
    """A span drawn freely: `text` at character `at` of line `line`, and
    `alts`, the (form, weight) pairs that could have stood there."""
    return Mark("free", family, line=line, at=at, text=text, alts=alts)


def contrast(family: str, answer: int, shortcut: str = "") -> Mark:
    """The `answer`-th answer line, which a shortcut answers as
    `shortcut` ("" where it is not said: the first word decides)."""
    return Mark("answer", family, answer=answer, shortcut=shortcut)


@dataclass(slots=True)
class Item:
    """One corpus record."""

    type: str
    layer: float = 0     # the level of what it says; 0.5 for the basic operators
    text: str = ""
    word: str = ""
    closed: bool = True
    outside: list[str] = field(default_factory=list)
    # what the record shows, for routing it to a split, not for the text:
    # «book:green» — a green book; «sum:3+4» — the fact 3 + 4 = 7
    tags: frozenset[str] = frozenset()
    # where it was drawn («stories:30:12» — chunk seed 30, the 12th draw):
    # its place in a release, so a record whose text changes stays put
    draw: str = ""
    # the text with the slots' own names (core/names.py): what the checks
    # read, and what tells two records apart when only their names differ
    plain: str = ""
    # a definition's place among those of its level: the depth of its card,
    # so a card's definition comes after those of the cards it names
    rank: int = 0
    # what the generator knows of the text that the text does not say
    # (`Mark`): read by training, never written to the release
    marks: tuple[Mark, ...] = ()


def dumps(items: list[Item]) -> str:
    """List of records → YAML; empty and default fields are omitted."""
    records = []
    for item in items:
        record = {"type": item.type}
        if item.layer:
            record["layer"] = item.layer
        record["text"] = item.text
        if item.word:
            record["word"] = item.word
        if not item.closed:                    # only the exception is written
            record["closed"] = False
            record["outside"] = item.outside
        records.append(record)
    return yamlio.dumps(records, block_keys=frozenset({"text"}))


def dump(items: list[Item], path: Path) -> None:
    path.write_text(dumps(items), encoding="utf-8")


def loads(text: str) -> list[Item]:
    """YAML written by `dumps` back into records."""
    return [Item(type=r["type"], layer=level(r.get("layer", 0)), text=r.get("text", ""),
                 word=r.get("word", ""), closed=r.get("closed", True),
                 outside=r.get("outside", []))
            for r in yamlio.loads(text)]


def load(path: Path) -> list[Item]:
    return loads(path.read_text(encoding="utf-8"))


def level(value) -> float:
    """A record's layer: a whole number, or 0.5 for the basic frames."""
    value = float(value)
    return int(value) if value.is_integer() else value
