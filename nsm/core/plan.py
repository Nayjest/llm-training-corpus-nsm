"""The world and actions — everything language-independent.

Each scenario used to be a separate Python function. Now it is derived
from data: an action in `packs/*.yaml` says what it needs (`requires`)
and what it changes (`add`/`del`), while `entails` gives the follow-up
sentences with «тому» ("so") and «після цього» ("after that"). The world
only holds facts and checks preconditions.

Countable things have amounts besides facts: `move` hands a number of
them from one holder to another (or from nowhere: found; to nowhere:
eaten), and `at` then says who has any at all.

`_` in a fact stands for anyone: `[spot, patient, _, _]` is "wherever
the thing lies now", so moving it needs no knowledge of where that is.

A new action in a pack joins the scenarios at once — no edits here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from nsm.core import yamlio

ROOT = Path(__file__).resolve().parent
PACKS = ROOT / "packs"

Fact = tuple[str, ...]          # ("at", "X", "A") — predicate + participants
ANY = "_"                       # a participant that matches anyone


@dataclass(frozen=True, slots=True)
class Entails:
    """A sentence that follows from an action rather than changing state."""

    pred: str
    args: dict[str, str]
    link: str = ""
    tense: str = "past"
    obvious: bool = False     # the action's own meaning: a text may leave it unsaid
    count: tuple[str, ...] = ()   # (thing, holder) roles: says how many are there now
    because: str = ""         # its own cause for "why", if not the action's:
                              # surprised because of what she thought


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
    move: tuple[str, str, str] = ()            # roles: what, from, to ("" = nowhere)
    # a step that tells how someone was, not what happened: «знав, що…»,
    # «дуже хотіла скупатися», «більше любила парк» — neither asked "when"
    # nor taken for the next event
    state: bool = False
    # its words already say when or where: «у суботу», «наступного дня»,
    # «біля води» — no "when" is asked of it, nor «Невідомо» of its story
    timed: bool = False

    @classmethod
    def of(cls, record: dict) -> Action:
        entails = tuple(
            Entails(e["pred"], e["args"], e.get("link", ""), e.get("tense", "past"),
                    bool(e.get("obvious")), tuple(e.get("count", ())), e.get("because", ""))
            for e in record.get("entails", ()))
        return cls(
            id=record["action"], roles=record["roles"], say=record["say"],
            requires=tuple(tuple(f) for f in record.get("requires", ())),
            forbids=tuple(tuple(f) for f in record.get("forbids", ())),
            add=tuple(tuple(f) for f in record.get("add", ())),
            delete=tuple(tuple(f) for f in record.get("del", ())),
            entails=entails, link=record.get("link", ""),
            because=record.get("because", ""),
            state=bool(record.get("state")), timed=bool(record.get("timed")),
            move=tuple(move.get(k, "") for k in ("what", "from", "to"))
            if (move := record.get("move")) else ())

    @staticmethod
    def _bind_one(fact: Fact, cast: dict[str, str]) -> Fact:
        return tuple(cast.get(part, part) for part in fact)


@dataclass(slots=True)
class World:
    """World state as a set of facts (participants come in as `cast`)."""

    facts: set[Fact] = field(default_factory=set)
    amounts: dict[tuple[str, str], int] = field(default_factory=dict)  # (thing, holder) → n
    changed: list[tuple[str, str]] = field(default_factory=list)    # by an action, in order
    moved: list[str] = field(default_factory=list)    # things an action took or gave
    held: list[tuple[str, str]] = field(default_factory=list)    # (thing, who) an action gave it

    def holds(self, fact: Fact) -> bool:
        if ANY not in fact:
            return fact in self.facts
        return any(_fits(f, fact) for f in self.facts)

    def count(self, thing: str, holder: str) -> int:
        return self.amounts.get((thing, holder), 0)

    def put(self, thing: str, holder: str, amount: int, by_action: bool = False) -> None:
        """Add (or take away) `amount` things; `at` follows: has any or not."""
        total = self.count(thing, holder) + amount
        self.amounts[(thing, holder)] = total
        if total > 0:
            self.facts.add(("at", thing, holder))
        else:
            self.facts.discard(("at", thing, holder))
        if by_action and (thing, holder) not in self.changed:
            self.changed.append((thing, holder))

    def can(self, action: Action, cast: dict[str, str], amount: int = 0) -> bool:
        what, source, _ = self._moved(action, cast)
        return (all(self.holds(Action._bind_one(f, cast)) for f in action.requires)
                and not any(self.holds(Action._bind_one(f, cast))
                            for f in action.forbids)
                and not (source and self.count(what, source) < amount))

    def apply(self, action: Action, cast: dict[str, str], amount: int = 0) -> None:
        held = {f for f in self.facts if f[0] == "at"}
        for fact in action.delete:
            bound = Action._bind_one(fact, cast)
            self.facts -= {f for f in self.facts if _fits(f, bound)}
        for fact in action.add:
            self.facts.add(Action._bind_one(fact, cast))
        what, source, target = self._moved(action, cast)
        if source:
            self.put(what, source, -amount, by_action=True)
        if target:
            self.put(what, target, amount, by_action=True)
        now = {f for f in self.facts if f[0] == "at"}
        for _, thing, _ in held ^ now:
            if thing not in self.moved:
                self.moved.append(thing)
        self.held += [(thing, who) for _, thing, who in sorted(now - held)
                      if (thing, who) not in self.held]

    @staticmethod
    def _moved(action: Action, cast: dict[str, str]) -> tuple[str, str, str]:
        if not action.move:
            return "", "", ""
        what, source, target = (cast.get(role, "") if role else "" for role in action.move)
        return what, source, target


def _fits(fact: Fact, pattern: Fact) -> bool:
    return len(fact) == len(pattern) and all(
        p == ANY or p == f for f, p in zip(fact, pattern))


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
