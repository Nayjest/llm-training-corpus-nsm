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

import functools
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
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
    # its time of day is what people know, not a detail of the story:
    # «прокинулася вранці», «знайшов подарунок наступного ранку». Its
    # «when» is asked, and `nsm.guess` counts it as knowledge, not as an
    # answer the question gives away
    known: bool = False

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
            known=bool(record.get("known")),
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


class PackError(ValueError):
    """A pack the loader will not read: what is wrong, a line each."""


# The keys each kind of pack record may have; any other is a misspelling
# that would be read as nothing. The first of each must be there (of a
# `vary` branch, either).
HEADER = ("pack", "about", "docs")
ACTION = ("action", "roles", "say", "requires", "forbids", "add", "del", "entails", "link",
          "because", "move", "state", "timed", "known")
ENTAILED = ("pred", "args", "link", "tense", "obvious", "count", "because")
MOVE = ("what", "from", "to")
SCENARIO = ("scenario", "people", "things", "start", "opening", "steps", "vary", "after",
            "numbers", "relations", "traits", "needs", "goal", "one_of", "cast", "adult",
            "langs", "genders", "asks", "children")
LINE = ("pred", "args", "fact", "when", "link", "because", "count", "rel", "tense", "either",
        "maybe")
STEP = ("action", "link", "amount", "by_kind", "when", "because", "rel")   # and the action's roles
BRANCH = ("on", "off")
STATE = ("state", "holds", "gone", "also_holds", "also_gone")
PRED = ("pred", "feeling", "own_cause", "trait")


def scenario_needs(record: dict) -> list[str]:
    """Keep an explicit action list, otherwise use first occurrence in the steps."""
    if "needs" in record or record.get("goal"):
        return record.get("needs") or []
    # Leave malformed steps to the validator, which can give a source location.
    return list(dict.fromkeys(step["action"] for step in record.get("steps") or ()
                              if isinstance(step, dict) and "action" in step))


@dataclass
class _Catalog:
    packs: dict[str, list[dict]]
    order: list[str]                 # parents before sequels, only for checking availability
    problems: list[str]


def problems(root: Path = PACKS) -> list[str]:
    """What is wrong in the packs, as `packs/<file>.yaml:<line>: what`:
    a record of no known kind, a key the loader does not read, a
    duplicate action or scenario, a step whose action does not exist,
    is not in the scenario's `needs` or is given a role the action does
    not have (or not given one it has), a `needs` or an `after` that
    names nothing, a header that is not the file's name, a `state` or a
    `pred` declared twice, a state without its two lines, a feeling
    neither good nor bad, a cycle of sequels."""
    return _catalog(root).problems


def _catalog(root: Path) -> _Catalog:
    """Validate the very records the loader will use, including disabled packs."""
    found: list[str] = []
    packs = {}
    records: list[tuple[str, int, dict]] = []      # (pack, line, record)
    for path in sorted(root.glob("*.yaml")):
        text = path.read_text(encoding="utf-8")
        starts = [i + 1 for i, line in enumerate(text.splitlines()) if line.startswith("- ")]
        listed = yamlio.loads(text)
        packs[path.stem] = listed
        if len(starts) != len(listed):
            found.append(f"{path.name}: {len(listed)} records, but {len(starts)} lines start one")
            starts = [0] * len(listed)
        records += [(path.stem, line, record) for line, record in zip(starts, listed)]

    def where(pack: str, line: int) -> str:
        return f"packs/{pack}.yaml:{line}"

    def keys(at: str, what: str, record: dict, allowed: tuple[str, ...], first: bool = True) -> None:
        if not isinstance(record, dict):
            found.append(f"{at}: {what} is not a mapping")
            return
        if first and allowed[0] not in record:
            found.append(f"{at}: {what} has no `{allowed[0]}`")
        unknown = [k for k in record if k not in allowed]
        if unknown:
            found.append(f"{at}: {what} has {', '.join(f'`{k}`' for k in unknown)}, "
                         f"which the loader does not read (it reads {', '.join(allowed)})")

    actions: dict[str, dict] = {}
    scenarios: dict[str, dict] = {}
    declared: dict[str, str] = {}               # a state or a pred → where
    for pack, line, record in records:
        at = where(pack, line)
        if isinstance(record, dict) and "action" in record:
            keys(at, f"action {record['action']}", record, ACTION)
            for key in ("roles", "say"):
                if key not in record:
                    found.append(f"{at}: action {record['action']} has no `{key}`")
            for e in record.get("entails", ()):
                keys(at, f"an entailment of {record['action']}", e, ENTAILED)
            if record.get("move"):
                keys(at, f"the move of {record['action']}", record["move"], MOVE)
            if record["action"] in actions:
                found.append(f"{at}: action {record['action']} again; the first is at "
                             f"{actions[record['action']]['at']}")
            else:
                actions[record["action"]] = {"at": at, "roles": record.get("roles") or {}}
        elif isinstance(record, dict) and "scenario" in record:
            keys(at, f"scenario {record['scenario']}", record, SCENARIO)
            if "people" not in record:
                found.append(f"{at}: scenario {record['scenario']} has no `people`")
            if record["scenario"] in scenarios:
                found.append(f"{at}: scenario {record['scenario']} again; the first is at "
                             f"{scenarios[record['scenario']]['at']}")
            else:
                scenarios[record["scenario"]] = {"at": at, "record": record}
        elif isinstance(record, dict) and ("state" in record or "pred" in record):
            kind = "state" if "state" in record else "pred"
            name = f"{kind} {record[kind]}"
            keys(at, name, record, STATE if kind == "state" else PRED)
            if kind == "state":
                found += [f"{at}: {name} has no `{key}`" for key in ("holds", "gone") if key not in record]
            elif record.get("feeling", "good") not in ("good", "bad"):
                found.append(f"{at}: {name} is a feeling neither good nor bad")
            if name in declared:
                found.append(f"{at}: {name} again; the first is at {declared[name]}")
            else:
                declared[name] = at
        elif isinstance(record, dict) and "pack" in record:
            keys(at, "the header", record, HEADER)
            if record["pack"] != pack:
                found.append(f"{at}: the header names pack {record['pack']}, the file is {pack}")
        else:
            found.append(f"{at}: a record that is no action, scenario, state, pred or header")

    order = TopologicalSorter()
    for name, entry in scenarios.items():
        at, s = entry["at"], entry["record"]
        for line in s.get("opening") or ():
            keys(at, f"an opening line of {name}", line, LINE)
        for branch in s.get("vary") or ():
            keys(at, f"a `vary` branch of {name}", branch, BRANCH, first=False)
        needs = scenario_needs(s)
        if s.get("goal") and not needs:
            found.append(f"{at}: goal scenario {name} has no actions in `needs`")
        for need in needs:
            if need not in actions:
                found.append(f"{at}: scenario {name} needs {need}, which no pack has")
        order.add(name)
        if parent := s.get("after"):
            if parent not in scenarios:
                found.append(f"{at}: scenario {name} comes after {parent}, which no pack has")
            else:
                order.add(name, parent)
        for step in s.get("steps") or ():
            if not isinstance(step, dict) or "action" not in step:
                found.append(f"{at}: a step of {name} names no action")
                continue
            action = step["action"]
            if action not in actions:
                found.append(f"{at}: a step of {name} takes {action}, which no pack has")
                continue
            if action not in needs:
                found.append(f"{at}: a step of {name} takes {action}, which its `needs` leaves out")
            roles = actions[action]["roles"]
            unknown = [k for k in step if k not in STEP and k not in roles]
            if unknown:
                found.append(f"{at}: a step of {name} gives {action} "
                             f"{', '.join(f'`{k}`' for k in unknown)}, no role of it "
                             f"(it has {', '.join(roles)})")
            missing = [r for r in roles if r not in step]
            if missing:
                found.append(f"{at}: a step of {name} leaves {action}'s "
                             f"{', '.join(f'`{r}`' for r in missing)} unbound")
    try:
        parents_first = list(order.static_order())
    except CycleError as error:
        cycle = error.args[1]
        found.append(f"{scenarios[cycle[0]]['at']}: `after` cycle: {' -> '.join(cycle)}")
        parents_first = []
    return _Catalog(packs, parents_first, found)


@dataclass(frozen=True)
class Laws:
    """What the packs' `state` and `pred` records say about the lines a
    scene may say, read from every pack, loaded or not: a line means the
    same in any scene that says it.

    A state is a fact the world keeps that the questions ask at the end
    of the story, from the world: «Чи правда, що Оля хоче пити? — Ні.»
    `holds` is the line a text says while it holds («хотіла пити»),
    `gone` the one once it does not («не хотіла пити»), and the question
    asks one of the two; `also_holds` and `also_gone` are other lines
    that say it holds («хотіла їсти й пити», «розсердилася») or that it
    does not («Олю звільнили»).

    A pred is a line with a meaning the questions read: a feeling good
    or bad («Як почувається Оля? — Погано»); `own_cause`, a feeling
    whose cause is the entailment's own `because` («Чому Оля
    здивувалася? — Бо думала, що слива на ліжку»); `trait`, a person's
    trait, the cause only of what that person does («Бо Андрій був
    добрий», not «Бо Софія була добра» for what Андрій did)."""

    body: dict[str, tuple[str, str]]          # a state → its `holds` and `gone` lines
    said: dict[str, tuple[str, ...]]          # a line → the states it says
    gone: frozenset[str]                      # the lines that say a state does not hold
    polarity: dict[str, bool]                 # a feeling → good (True) or bad
    own_cause: frozenset[str]
    traits: frozenset[str]


@functools.cache
def laws(root: Path = PACKS) -> Laws:
    body: dict[str, tuple[str, str]] = {}
    said: dict[str, tuple[str, ...]] = {}
    gone: set[str] = set()
    polarity: dict[str, bool] = {}
    own_cause: set[str] = set()
    traits: set[str] = set()
    for path in sorted(root.glob("*.yaml")):
        for record in yamlio.loads(path.read_text(encoding="utf-8")):
            if "action" in record:          # an action's `state: true` is no state record
                continue
            if "state" in record:
                state = record["state"]
                body[state] = (record["holds"], record["gone"])
                ends = [record["gone"], *record.get("also_gone", ())]
                gone.update(ends)
                for line in (record["holds"], *record.get("also_holds", ()), *ends):
                    said[line] = said.get(line, ()) + (state,)
            elif "pred" in record:
                if "feeling" in record:
                    polarity[record["pred"]] = record["feeling"] == "good"
                if record.get("own_cause"):
                    own_cause.add(record["pred"])
                if record.get("trait"):
                    traits.add(record["pred"])
    return Laws(body, said, frozenset(gone), polarity, frozenset(own_cause), frozenset(traits))


def read_packs(names: list[str] | None = None, root: Path = PACKS, *,
               unavailable: dict[str, str] | None = None
               ) -> tuple[dict[str, Action], list[dict], list[str]]:
    """Read packs: actions, scenarios, names of the loaded packs.

    A pack is a file `packs/<name>.yaml` with a list of records: `action`
    or `scenario`. To disable a pack, do not name it; scenarios whose
    actions or earlier parts are missing drop out (see `needs` and `after`).
    A caller can collect the reason for each omission in `unavailable`.

    A pack name that is no file, or anything `problems` finds in any
    pack, is a `PackError`: a misspelt key would otherwise be read as
    nothing, and a step would quietly not happen.
    """
    catalog = _catalog(root)
    available = list(catalog.packs)
    unknown = [n for n in names or () if n not in available]
    if unknown:
        raise PackError(f"no such pack: {', '.join(unknown)}; there are {', '.join(available)}")
    found = catalog.problems
    if found:
        raise PackError(f"{len(found)} problems in the packs:\n" + "\n".join(found))
    chosen = list(names or available)
    actions: dict[str, Action] = {}
    scenarios: dict[str, dict] = {}
    for name in chosen:
        for record in catalog.packs[name]:
            if "action" in record:
                actions[record["action"]] = Action.of(record)
            elif "scenario" in record:
                scenarios[record["scenario"]] = {**record, "pack": name,
                                                  "needs": scenario_needs(record)}
    # Resolve dependencies in graph order, then draw in the original pack order.
    providers = {r["action"]: pack for pack, rows in catalog.packs.items()
                 for r in rows if "action" in r}
    blocked = {r["scenario"]: f"{r['scenario']} (pack {pack})"
               for pack, rows in catalog.packs.items() if pack not in chosen
               for r in rows if "scenario" in r}
    for name in catalog.order:
        if name in blocked:
            continue
        s = scenarios[name]
        parent = s.get("after")
        missing = [f"{a} ({providers[a]})" for a in s["needs"] if a not in actions]
        if parent in blocked:
            blocked[name] = f"{name} -> {blocked[parent]}"
        elif missing:
            blocked[name] = f"{name} -> {', '.join(missing)}"
        elif parent and (langs := scenarios[parent].get("langs")):
            # An empty list means all languages, so an empty intersection
            # has to exclude the scenario altogether.
            s["langs"] = [code for code in langs if not s.get("langs") or code in s["langs"]]
            if not s["langs"]:
                blocked[name] = f"{name} -> {parent} (no shared language)"
    if unavailable is not None:
        unavailable.update(blocked)
    return actions, [s for name, s in scenarios.items() if name not in blocked], chosen
