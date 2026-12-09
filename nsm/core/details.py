"""Details: what a scene knows of a thing, said beside it.

«Я знайшла чашку, яку так довго шукала», «Мама дала мені грушу, яку я
так хотіла з'їсти». A detail is a fact the scene already holds, said or
not — a search before the find, a want before the gift (`Scene.since`) —
told as a relative clause right after the thing is named. The realizer
decides whether it can be (`Language._detail`); this module only says
which details a text has to offer. Nothing is made up: without the fact
there is no detail, and a detail is never asked about, so no answer
changes with it.

What a thing is for (`use` in objects.yaml) is said only where it is the
obvious reason to want it: a book to read, a pear to eat, juice to
drink, a ball to play with. The same `use` gives a want its purpose
where the text says the want itself: «Ірина дуже хотіла почитати
книжку» (`want_thing_<use>` among a language's templates).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from nsm.core import yamlio
from nsm.core.story import OBJECTS, Concept, Entity, Prop

# what a detail may be about: things one has, gives, looks for — not a
# person, a pet, a game or a skill
THINGS = frozenset({Concept.THING, Concept.TOY, Concept.FOOD, Concept.DRINK, Concept.CLOTHES})


@dataclass(frozen=True, slots=True)
class Kind:
    """A detail of one kind: the fact it tells, and what tells that fact
    itself — then the detail would only say it again («Довго шукала її.
    Нарешті знайшла її, яку так довго шукала»)."""

    fact: str                    # («searching», who, thing) in `Scene.since`
    said_by: frozenset[str]      # predicates that tell the fact itself
    strict: bool                 # held before the clause's moment, not at it
    by_use: bool = False         # told by what the thing is for: `wanted_eat`


KINDS = {
    # «…, яку так довго шукала»: the search came before the find
    "searched": Kind("searching", frozenset({"search", "look_in", "look_spot"}), strict=True),
    # «…, яку так хотіла з'їсти»: wanted before, or when, it came
    "wanted": Kind("wants", frozenset({"want_thing", "want_thing_too"}), strict=False,
                   by_use=True),
}


@dataclass(frozen=True, slots=True)
class Detail:
    """One detail a text may say: its template is `detail_<key>`."""

    key: str                     # searched, wanted_eat
    who: Entity                  # who searched, who wanted
    thing: Entity
    since: int                   # the moment its fact first held
    strict: bool
    use: str = ""                # what the thing is for, for `wanted`


@cache
def uses() -> dict[str, str]:
    """Object → what it is for, where that is the obvious reason to want
    it (objects.yaml `use`)."""
    records = yamlio.loads(OBJECTS.read_text(encoding="utf-8"))
    return {r["object"]: r["use"] for r in records if r.get("use")}


def use_of(entity: Entity | None) -> str:
    return uses().get(entity.object, "") if entity is not None else ""


def candidates(props: list[Prop], since: dict[tuple[str, ...], int]) -> tuple[Detail, ...]:
    """The details a text of these props may say, in a fixed order (a
    scene's facts are a set). A thing counted («три груші») is left out:
    a plural form may look like the singular one the clause ends with
    («книжки»); so is a thing called by its kind somewhere (м'яч, then
    «іграшка»), where «…, з яким так хотів погратися» would answer «Чи
    м'яч — це іграшка?» before it is asked."""
    if not since:
        return ()
    entities: dict[str, Entity] = {}
    objects: dict[str, set[str]] = {}
    counted: set[str] = set()
    for p in props:
        for e in p.args.values():
            entities.setdefault(e.key, e)
            objects.setdefault(e.key, set()).add(e.object)
            if p.count:
                counted.add(e.key)
    said = [(p.pred.removeprefix("told_"), {e.key for e in p.args.values()}) for p in props]
    found: list[Detail] = []
    for name, kind in KINDS.items():
        for fact, moment in since.items():
            if len(fact) != 3 or fact[0] != kind.fact:
                continue
            who, thing = entities.get(fact[1]), entities.get(fact[2])
            if (who is None or thing is None or who.concept is not Concept.PERSON
                    or thing.concept not in THINGS or thing.key in counted
                    or len(objects[thing.key]) > 1):
                continue
            if any(pred in kind.said_by and {who.key, thing.key} <= keys for pred, keys in said):
                continue
            use = use_of(thing)
            if kind.by_use and not use:
                continue
            found.append(Detail(f"{name}_{use}" if kind.by_use else name, who, thing,
                                moment, kind.strict, use))
    return tuple(sorted(found, key=lambda d: (d.key, d.who.key, d.thing.key)))


def ids(props: list[Prop], since: dict[tuple[str, ...], int]) -> set[str]:
    """What details and purposes may add to a text, as world ids (cards):
    «шукала» for a search, «почитати» for a book that was wanted."""
    found = {use_of(p.args.get("patient")) for p in props if p.pred == "want_thing"}
    found |= {"search" if d.key == "searched" else d.use for d in candidates(props, since)}
    return found - {""}
