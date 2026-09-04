"""Світ і дії — усе мовно-незалежне.

Раніше кожен сюжет був окремою функцією на Python. Тепер він виводиться
з даних: дія в `packs/*.yaml` каже, що їй потрібно (`requires`) і що
вона змінює (`add`/`del`), а `entails` дає речення-наслідки з «тому» і
«після цього». Світ лише тримає факти й перевіряє передумови.

Нова дія в наборі одразу входить у сюжети — без правок тут.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from nsm.core import yamlio

ROOT = Path(__file__).resolve().parent
PACKS = ROOT / "packs"

Fact = tuple[str, ...]          # ("at", "X", "A") — предикат і ключі учасників


@dataclass(frozen=True, slots=True)
class Entails:
    """Речення, що випливає з дії, а не змінює стан."""

    pred: str
    args: dict[str, str]
    link: str = ""
    tense: str = "past"


@dataclass(frozen=True, slots=True)
class Action:
    """Дія світу: ролі, передумови, наслідки, чим промовляється."""

    id: str
    roles: dict[str, str]                       # роль → семантичний клас
    say: str
    requires: tuple[Fact, ...] = ()
    forbids: tuple[Fact, ...] = ()              # чого НЕ має бути
    add: tuple[Fact, ...] = ()
    delete: tuple[Fact, ...] = ()
    entails: tuple[Entails, ...] = ()
    link: str = ""
    because: str = ""                          # предикат-причина для «чому»

    @classmethod
    def of(cls, record: dict) -> Action:
        entails = tuple(
            Entails(e["pred"], e["args"], e.get("link", ""), e.get("tense", "past"))
            for e in record.get("entails", ()))
        return cls(
            id=record["action"], roles=record["roles"], say=record["say"],
            requires=tuple(tuple(f) for f in record.get("requires", ())),
            forbids=tuple(tuple(f) for f in record.get("forbids", ())),
            add=tuple(tuple(f) for f in record.get("add", ())),
            delete=tuple(tuple(f) for f in record.get("del", ())),
            entails=entails, link=record.get("link", ""),
            because=record.get("because", ""))

    @staticmethod
    def _bind_one(fact: Fact, cast: dict[str, str]) -> Fact:
        return tuple(cast.get(part, part) for part in fact)


@dataclass(slots=True)
class World:
    """Стан світу як множина фактів плюс учасники сцени."""

    facts: set[Fact] = field(default_factory=set)

    def holds(self, fact: Fact) -> bool:
        return fact in self.facts

    def can(self, action: Action, cast: dict[str, str]) -> bool:
        return (all(self.holds(Action._bind_one(f, cast)) for f in action.requires)
                and not any(self.holds(Action._bind_one(f, cast))
                            for f in action.forbids))

    def apply(self, action: Action, cast: dict[str, str]) -> None:
        for fact in action.delete:
            self.facts.discard(Action._bind_one(fact, cast))
        for fact in action.add:
            self.facts.add(Action._bind_one(fact, cast))


def read_packs(names: list[str] | None = None,
               root: Path = PACKS) -> tuple[dict[str, Action], list[dict], list[str]]:
    """Прочитати набори: дії, сюжети, назви завантажених наборів.

    Набір — це файл `packs/<назва>.yaml` зі списком записів: `action`
    або `scenario`. Вимкнути набір — не назвати його; сюжети, чиїх дій
    нема, самі випадають (див. `needs`).
    """
    available = sorted(p.stem for p in root.glob("*.yaml"))
    chosen = [n for n in (names or available) if n in available]
    actions: dict[str, Action] = {}
    scenarios: list[dict] = []
    for name in chosen:
        for record in yamlio.loads((root / f"{name}.yaml").read_text(encoding="utf-8")):
            if "action" in record:
                actions[record["action"]] = Action.of(record)
            elif "scenario" in record:
                scenarios.append({**record, "pack": name})
    ready = [s for s in scenarios
             if all(need in actions for need in s.get("needs", ()))]
    return actions, ready, chosen
