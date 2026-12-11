"""Writing and reading the corpus: the same records, the same YAML (`yamlio`).

Multi-line text goes into a `|-` block scalar, so a dialogue reads as a
dialogue rather than as a line full of \n.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from nsm.core import yamlio


@dataclass(slots=True)
class Item:
    """One corpus record."""

    type: str
    layer: int = 0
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
    return [Item(type=r["type"], layer=int(r.get("layer", 0)), text=r.get("text", ""),
                 word=r.get("word", ""), closed=r.get("closed", True),
                 outside=r.get("outside", []))
            for r in yamlio.loads(text)]


def load(path: Path) -> list[Item]:
    return loads(path.read_text(encoding="utf-8"))
