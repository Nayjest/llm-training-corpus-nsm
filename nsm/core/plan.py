"""The world and actions — everything language-independent.

Each scenario used to be a separate Python function. Now it is derived
from data: an action in `packs/*.yaml` says what it needs (`requires`)
and what it changes (`add`/`del`), while `entails` gives the follow-up
sentences with «тому» ("so") and «після цього» ("after that"). The world
only holds facts and checks preconditions.

A new action in a pack joins the scenarios at once — no edits here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from nsm.core import yamlio

ROOT = Path(__file__).resolve().parent
PACKS = ROOT / "packs"

Fact = tuple[str, ...]          # ("at", "X", "A") — predicate + participants


@dataclass(frozen=True, slots=True)
class Entails:
    """A sentence that follows from an action rather than changing state."""

    pred: str
    args: dict[str, str]
    link: str = ""
    tense: str = "past"
    obvious: bool = False     # the action's own meaning: a text may leave it unsaid


@dataclass(frozen=True, slots=True)
class Action:
    """A world action: roles, preconditions, effects, how it is said."""

    id: str
    roles: dict[str, str]                       # role → semantic class
    say: str
    requires: tuple[Fact, ...] = ()
    forbids: tuple[Fact, ...] = ()              # what must NOT hold
    add: tuple[Fact, ...] = ()
    delete: tuple[Fact, ...] = ()
    entails: tuple[Entails, ...] = ()
    link: str = ""
    because: str = ""                          # cause predicate for "why"

    @classmethod
    def of(cls, record: dict) -> Action:
        entails = tuple(
            Entails(e["pred"], e["args"], e.get("link", ""), e.get("tense", "past"),
                    bool(e.get("obvious")))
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
    """World state as a set of facts (participants come in as `cast`)."""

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
    """Read packs: actions, scenarios, names of the loaded packs.

    A pack is a file `packs/<name>.yaml` with a list of records: `action`
    or `scenario`. To disable a pack, do not name it; scenarios whose
    actions are missing drop out by themselves (see `needs`).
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
