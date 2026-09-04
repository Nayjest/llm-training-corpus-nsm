"""Запис і читання корпусу: ті самі записи, той самий YAML (`yamlio`).

Багаторядковий текст іде блоковим скаляром `|-`, тому діалог видно як
діалог, а не як рядок із \n.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from nsm.core import yamlio


@dataclass(slots=True)
class Item:
    """Один запис корпусу."""

    type: str
    layer: int = 0
    text: str = ""
    word: str = ""
    closed: bool = True
    outside: list[str] = field(default_factory=list)


def dumps(items: list[Item]) -> str:
    """Список записів → YAML; порожні й типові поля пропускаються."""
    records = []
    for item in items:
        record = {"type": item.type}
        if item.layer:
            record["layer"] = item.layer
        record["text"] = item.text
        if item.word:
            record["word"] = item.word
        if not item.closed:                    # незамкнене — виняток, його й видно
            record["closed"] = False
            record["outside"] = item.outside
        records.append(record)
    return yamlio.dumps(records, block_keys=frozenset({"text"}))


def dump(items: list[Item], path: Path) -> None:
    path.write_text(dumps(items), encoding="utf-8")


def loads(text: str) -> list[Item]:
    """YAML, що написав `dumps`, назад у записи."""
    return [Item(type=r["type"], layer=int(r.get("layer", 0)), text=r.get("text", ""),
                 word=r.get("word", ""), closed=r.get("closed", True),
                 outside=r.get("outside", []))
            for r in yamlio.loads(text)]


def load(path: Path) -> list[Item]:
    return loads(path.read_text(encoding="utf-8"))
