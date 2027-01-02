"""Proper-name records: a person's name itself. Which word is the first name
and which the surname, a child's surname, a name in another case, and
how one greets someone.

    У списку записано: «Ткач Олена».
    > Яке тут прізвище?
    < Ткач.
    > Як записати це, почавши з імені?
    < Олена Ткач.

    Пан Ткач допоміг Наумові. Наум подякував йому, довго говорив із ним і запросив його на чай.
    > Кому подякував Наум?
    < Панові Ткачу.

The kinds, each where the language's `propername` section has it:

- `parts`: one person as a list writes them, in each order the
  language writes a name («Олена Ткач», «Ткач Олена»; "Smith, Anna";
  «García López, Ana»). What the first name is, what the surname (or
  each of two), whether it is a man or a woman, and the name in the
  other order.
- `family`: a parent («Іван Пустовий») or both parents (Spanish) and a
  son and a daughter called by their first names. What each child's
  surname is: the parent's in the form of the child's gender
  (Пустовий → Пустова, Kowalski → Kowalska, Ткаченко → Ткаченко), or
  the father's first surname and the mother's first («García Pérez»).
- `case`: someone named by a style of the section («пан Ткач», «Іван
  Ткач», «пан Іван», «Іван») helps someone else, who then does three
  things to them, said with pronouns: «подякував йому, довго говорив із
  ним і запросив його на чай». Whom each was done to: the name in the
  case the verb takes, «Панові Ткачу», «З паном Ткачем», «Пана Ткача».
  Only where the language declines a name.
- `address`: someone has a neighbour and a friend, each named in full.
  How they greet each: politely, by the title and the surname or first
  name the language greets with («Добрий день, пане Ткачу!», «Dzień
  dobry, panie Janie!», "Good morning, Ms. Smith!"), or as a friend, by
  the first name («Привіт, Олено!»), each in the vocative.

The names are those of first_names.yaml and surnames.yaml, drawn on
their ring as every record's people are (core/names.py), from the
held-out ones where the language is told of them: a record of train
never shows one. A name drawn is one a reader can tell (`clear`): a
first name of one gender, a family whose surnames are no other
family's, and no name whose form in a case the kind says is another
name's of that gender («Roberta» is Robert's and Roberto's). A `parts`
record never shows a pair that reads both ways, a first name that is
also a surname next to a surname that is also a first name. The records draw
their own names, with no marker in their text, so the text the checks
read is the text itself. The genders, orders, roles and styles come in
turn, so each is as common as the others; `nsm.validate` reads every
record back from its first line and answers its questions again.
"""

from __future__ import annotations

import itertools
import random
import re
from collections.abc import Iterator
from dataclasses import dataclass

from nsm.core import draws, names
from nsm.core.realize import Language, listed, opened

KINDS = ("parts", "family", "case", "address")
RECORDS = 128             # records of each kind a language has: 2 to the 7th, so every turn comes round
FRAMES = 3                # case: the things done to someone, of those the language has
ROLES = ("polite", "familiar")


@dataclass(frozen=True, slots=True)
class Person:
    gender: str                       # m, f
    first: dict | None = None         # the first name's forms; None where the text never says it
    family: dict | None = None        # the surname's family: {"m": forms, "f": forms}
    family2: dict | None = None       # a second surname's (Spanish)

    def key(self) -> tuple:
        """Who this is, by the names' own nominatives."""
        return (self.gender, self.first and self.first["name"],
                self.family and self.family["m"]["name"], self.family2 and self.family2["m"]["name"])


@dataclass(frozen=True, slots=True)
class Record:
    kind: str
    people: tuple[Person, ...]
    variant: int = 0                  # parts: the order the list writes; family: the `say` used;
                                      # case: the style the first person is named by
    frames: tuple[str, ...] = ()      # case: what was done, in the order said
    roles: tuple[str, ...] = ()       # address: the second and third person's, ROLES
    asked: tuple[str, ...] = ()       # what it asks, in turn: a part, a frame, a person's place


# --- who is drawn ------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Clear:
    """The names a record draws from: those a reader can tell apart."""

    first: dict[str, list[dict]]      # gender → first names
    rare: dict[str, list[dict]]       # gender → `rare` first names
    families: list[dict]


def clear(lang: Language, kind: str) -> Clear:
    """The pool's names (train's, or the held-out ones where the language
    is told of them) that read one way only: a first name the list has
    for one gender, a family whose surnames are no other family's. And
    where a kind says a name in a case, no other name of its gender has
    the same form in that case: Polish «Roberta» is Robert and Roberto
    both, so a text that says only «przywita Roberta» names neither."""
    key = (id(lang), kind)
    if key not in _CLEAR:
        pool = names.pools(lang)[1 if lang.held else 0]
        genders: dict[str, set[str]] = {}            # a first name → the genders it is of
        for g in "mf":
            for entry in lang.first_names.get(g, ()):
                genders.setdefault(entry["name"], set()).add(g)
        families: dict[str, set[int]] = {}           # a surname → the families it is of
        for i, family in enumerate(lang.surnames):
            for g in "mf":
                families.setdefault(family[g]["name"], set()).add(i)
        mine = {id(f): i for i, f in enumerate(lang.surnames)}
        cases = said_in(lang, kind)
        shared = {g: _shared(lang, [*lang.first_names.get(g, ())], cases) for g in "mf"}
        shared_families = {g: _shared(lang, [f[g] for f in lang.surnames], cases) for g in "mf"}

        def one_way(entry: dict, g: str, among: dict) -> bool:
            return not any(_form(lang, entry, c) in among[g][c] for c in cases)

        first, rare = ({g: [e for e in found[g] if genders[e["name"]] == {g}
                            and one_way(e, g, shared)] for g in "mf"}
                       for found in (pool.first, pool.rare))
        kept = [f for f in pool.families
                if all(families[f[g]["name"]] == {mine[id(f)]} and one_way(f[g], g, shared_families)
                       for g in "mf")]
        _CLEAR[key] = (lang, Clear(first, rare, kept))
    return _CLEAR[key][1]


_CLEAR: dict[tuple, tuple[Language, Clear]] = {}     # the language kept, so the id is its own


def _form(lang: Language, entry: dict, case: str) -> str:
    """A name's form in a case, as names.declined takes it."""
    like = lang.naming.get("like", {})
    return entry.get(case) or entry.get(like.get(case, case)) or entry["name"]


def _shared(lang: Language, entries: list[dict], cases: set[str]) -> dict[str, set[str]]:
    """Case → the forms two names or more of `entries` have in it."""
    out = {}
    for case in cases:
        owners: dict[str, set[str]] = {}
        for entry in entries:
            owners.setdefault(_form(lang, entry, case), set()).add(entry["name"])
        out[case] = {form for form, who in owners.items() if len(who) > 1}
    return out


def said_in(lang: Language, kind: str) -> set[str]:
    """The cases a kind's text and questions say its people in
    («{y[gen]}»), the nominative among them: what a reader reads them by."""
    said = section(lang, kind)
    texts = [*listed_of(said.get("say", "")), said.get("then", ""), said.get("ask", "")]
    texts += [f[0] + f[1] for f in said.get("frames", {}).values()]    # said and asked, not answered
    cases = {case for role, case in re.findall(r"\{(\w+)\[(\w+)\]\}", " ".join(texts))
             if role not in ("gx", "gy")}
    return {"name" if c == "nom" else c for c in cases} | {"name"}


def _first(lang: Language, kind: str, g: str, rng: random.Random, taken: set[str]) -> dict:
    """A first name of a gender: a `rare` one as often as the grammar's
    `naming: rare` says, as in every record (names.cast)."""
    pool = clear(lang, kind)
    rare = pool.rare[g] and rng.random() < float(lang.naming.get("rare", 0))
    return names.draw((pool.rare if rare else pool.first)[g], rng, taken)


def _person(lang: Language, kind: str, g: str, rng: random.Random, taken: set[str],
            surnames: int = 1) -> Person:
    """Someone of a gender with a first name and `surnames` surnames."""
    pool = clear(lang, kind).families
    families = [names.draw(pool, rng, taken) for _ in range(surnames)]
    return Person(g, _first(lang, kind, g, rng, taken), *families)


def both_ways(lang: Language, p: Person) -> bool:
    """Whether a list could have the first name and the surname the other
    way round: the first name is a surname too, and the surname a first
    name («Лазар Корній»)."""
    key = (id(lang), "nominatives")
    if key not in _CLEAR:
        firsts = {e["name"] for g in "mf" for e in lang.first_names.get(g, ())}
        families = {f[g]["name"] for f in lang.surnames for g in "mf"}
        _CLEAR[key] = (lang, (firsts, families))
    firsts, families = _CLEAR[key][1]
    return p.first["name"] in families and any(f[p.gender]["name"] in firsts
                                               for f in (p.family, p.family2) if f)


def section(lang: Language, kind: str) -> dict:
    return lang.propername[kind]


def kinds(lang: Language) -> tuple[str, ...]:
    """The kinds the language has: those its `propername` section says."""
    return tuple(k for k in KINDS if k in lang.propername)


def surnames(template: str) -> int:
    return 2 if "{surname2}" in template else 1 if "{surname" in template else 0


def two_parents(lang: Language) -> bool:
    """Whether a family is told of both parents: where a child's surname
    takes one of each (Spanish)."""
    return "{father" in "".join(section(lang, "family")["say"])


def draw(lang: Language, kind: str, i: int) -> Record:
    """The i-th record of a kind: genders, orders, roles and styles in
    turn, the names and the rest drawn from a seed of its own."""
    rng = draws.rng(f"propername:{kind}:{i}")
    said = section(lang, kind)
    taken: set[str] = set()
    g, h = "mf"[i % 2], "mf"[i // 2 % 2]
    if kind == "parts":
        orders = said["orders"]
        order = i // 2 % len(orders)
        for _ in range(names.TRIES):
            p = _person(lang, kind, g, rng, set(taken), max(map(surnames, orders)))
            if not both_ways(lang, p):
                break
        asked = [*said["asks"], "swap"]
        rng.shuffle(asked)
        return Record(kind, (p,), order, asked=tuple(asked))
    if kind == "family":
        variant = i // (1 if two_parents(lang) else 2) % len(said["say"])
        if two_parents(lang):
            parents = (_person(lang, kind, "m", rng, taken, 2), _person(lang, kind, "f", rng, taken, 2))
        else:
            parents = (_person(lang, kind, g, rng, taken),)
        children = tuple(Person(c, _first(lang, kind, c, rng, taken)) for c in "mf")
        asked = ["son", "daughter"]
        rng.shuffle(asked)
        return Record(kind, parents + children, variant, asked=tuple(asked))
    if kind == "case":
        styles = said["styles"]
        style = i // 4 % len(styles)
        x = _person(lang, kind, g, rng, taken, surnames(styles[style]))
        y = Person(h, _first(lang, kind, h, rng, taken))
        frames = tuple(sorted(rng.sample(list(said["frames"]), FRAMES), key=list(said["frames"]).index))
        asked = list(frames)
        rng.shuffle(asked)
        return Record(kind, (x, y), style, frames, asked=tuple(asked))
    y = Person(g, _first(lang, kind, g, rng, taken))
    roles = ROLES if i // 2 % 2 == 0 else ROLES[::-1]
    a, b = (_person(lang, kind, "mf"[i // d % 2], rng, taken) for d in (4, 8))
    asked = [1, 2] if rng.random() < 0.5 else [2, 1]
    return Record(kind, (y, a, b), roles=roles, asked=tuple(str(k) for k in asked))


_MADE: dict[int, tuple[Language, tuple[Record, ...]]] = {}


def _draws(lang: Language) -> Iterator[Record]:
    for kind in kinds(lang):
        for i in range(RECORDS):
            yield draw(lang, kind, i)


def made(lang: Language | None = None) -> list[Record]:
    """Every record of the language (Ukrainian's stand for all where no
    language is given), RECORDS of each kind it has."""
    lang = lang or Language.load("uk")
    key = id(lang)
    if key not in _MADE:
        _MADE[key] = (lang, tuple(_draws(lang)))
    return list(_MADE[key][1])


def iter_records(lang: Language) -> Iterator[tuple[Record, str]]:
    """Draw just the requested prefix without populating the full cache."""
    for r in _draws(lang):
        yield r, render(lang, r)


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made(lang)]


# --- the text ----------------------------------------------------------------

def title(lang: Language, kind: str, g: str) -> dict:
    """The title a kind names someone of a gender with: its section's own
    (Spanish «señor» to greet) or the first of the language's."""
    titles = section(lang, kind).get("titles") or lang.naming["titles"]
    return titles[g][0]


def called(lang: Language, kind: str, p: Person, style: str) -> dict[str, str]:
    """Someone named by a style («{title} {surname}») in every case, the
    nominative as `nom`."""
    parts: dict[str, dict] = {}
    if "{first}" in style:
        parts["first"] = p.first
    if "{surname" in style:
        parts["surname"] = p.family[p.gender]
    if "{surname2}" in style:
        parts["surname2"] = p.family2[p.gender]
    if "{title}" in style:
        parts["title"] = title(lang, kind, p.gender)
    return {"nom" if case == "name" else case: form
            for case, form in names.declined(lang, style, parts).items()}


def agreeing(lang: Language, kind: str, g: str) -> dict[str, str]:
    """The words of a kind that agree with someone of a gender."""
    return {k: v[g] for k, v in section(lang, kind).get("by_gender", {}).items()}


def child(r: Record, k: int) -> Person:
    """A child of a family record with its surnames: the parent's, or
    the father's first and the mother's first."""
    p, parents = r.people[k], len(r.people) - 2
    return Person(p.gender, p.first, r.people[0].family, r.people[1].family if parents == 2 else None)


def _slots(lang: Language, r: Record) -> dict:
    """What the first line of a record fills, by name."""
    said = section(lang, r.kind)
    p = r.people
    if r.kind == "parts":
        return {"name": called(lang, r.kind, p[0], said["orders"][r.variant])["nom"]}
    if r.kind == "family":
        parents = ({"father": called(lang, r.kind, p[0], said["parent"]),
                    "mother": called(lang, r.kind, p[1], said["parent"])} if len(p) == 4
                   else {"parent": called(lang, r.kind, p[0], said["parent"])})
        return parents | {"son": called(lang, r.kind, p[-2], "{first}"),
                          "daughter": called(lang, r.kind, p[-1], "{first}")}
    if r.kind == "case":
        x, y = p
        return {"x": called(lang, r.kind, x, said["styles"][r.variant]),
                "y": called(lang, r.kind, y, "{first}"),
                "gx": agreeing(lang, r.kind, x.gender), "gy": agreeing(lang, r.kind, y.gender)}
    y, a, b = p
    return {"y": called(lang, r.kind, y, "{first}"),
            "a": called(lang, r.kind, a, "{first} {surname}"),
            "b": called(lang, r.kind, b, "{first} {surname}"),
            "a_role": said["roles"][r.roles[0]][a.gender],
            "b_role": said["roles"][r.roles[1]][b.gender]}


def sentence(lang: Language, text: str) -> str:
    """A sentence or a line: its euphony, its first letter up (after an
    opening «¿» or «¡» too)."""
    return lang.fill(opened(text))


def opening(lang: Language, r: Record) -> str:
    said, slots = section(lang, r.kind), _slots(lang, r)
    if r.kind == "family":
        return sentence(lang, said["say"][r.variant].format(**slots))
    if r.kind == "case":
        did = listed([said["frames"][f][0].format(**slots) for f in r.frames], said["and"])
        return " ".join(sentence(lang, s.format(did=did, **slots)) for s in (said["say"], said["then"]))
    return sentence(lang, said["say"].format(**slots))


def ask(lang: Language, r: Record, what: str) -> str:
    """A question of the record: `what` it asks."""
    said, slots = section(lang, r.kind), _slots(lang, r)
    if r.kind == "parts":
        if what == "swap":
            return sentence(lang, said["swap"][1 - r.variant])
        return sentence(lang, said["asks"][what])
    if r.kind == "family":
        k = -2 if what == "son" else -1
        return sentence(lang, said["ask"].format(child=called(lang, r.kind, r.people[k], "{first}")))
    if r.kind == "case":
        return sentence(lang, said["frames"][what][1].format(**slots))
    x = r.people[int(what)]
    return sentence(lang, said["ask"].format(y=slots["y"], x=called(lang, r.kind, x, "{first}")))


def answer(lang: Language, r: Record, what: str) -> str:
    """What the record's text gives for a question."""
    said = section(lang, r.kind)
    if r.kind == "parts":
        p = r.people[0]
        if what == "swap":
            told = called(lang, r.kind, p, said["orders"][1 - r.variant])["nom"]
        elif what == "gender":
            told = said["genders"][p.gender]
        else:
            told = called(lang, r.kind, p, "{" + what + "}")["nom"]
        return sentence(lang, f"{told}.")
    if r.kind == "family":
        c = child(r, -2 if what == "son" else -1)
        return sentence(lang, called(lang, r.kind, c, said["surname"])["nom"] + ".")
    if r.kind == "case":
        return sentence(lang, said["frames"][what][2].format(**_slots(lang, r)))
    k = int(what)
    role = r.roles[k - 1]
    x = called(lang, r.kind, r.people[k], said["styles"][role])
    return sentence(lang, said["greet"][role].format(x=x))


def questions(lang: Language, r: Record) -> tuple[str, ...]:
    """Everything a record of its kind could be asked."""
    if r.kind == "parts":
        return (*section(lang, r.kind)["asks"], "swap")
    if r.kind == "family":
        return ("son", "daughter")
    if r.kind == "case":
        return r.frames
    return ("1", "2")


def render(lang: Language, r: Record) -> str:
    out = [opening(lang, r)]
    for what in r.asked:
        out.append(f"> {ask(lang, r, what)}")
        out.append(f"< {answer(lang, r, what)}")
    return "\n".join(out)


def listed_of(found: str | list[str]) -> list[str]:
    """A template or a list of variants, as a list."""
    return [found] if isinstance(found, str) else list(found)


def subsets(frames: list[str]) -> list[tuple[str, ...]]:
    """Every FRAMES of the frames, in the order they are said."""
    return list(itertools.combinations(frames, FRAMES))

