"""Relation records: two facts joined into a new one.

    Відповідай лише на підставі сказаного: якщо з нього відповідь не випливає, відповідь — «невідомо».
    Оля народилася раніше, ніж Петро. Іван народився пізніше, ніж Петро. Ганна народилася раніше, ніж Петро.
    > Хто народився раніше: Оля чи Іван?
    < Оля.
    > Хто з них народився найраніше?
    < Невідомо.
    > Чи народилася Ганна раніше, ніж Іван?
    < Так.

    Ганна — мама Олі. Петро — брат Олі. Оля — мама Івана.
    > Ким Ганна доводиться Іванові?
    < Бабусею.
    > Ким Петро доводиться Іванові?
    < Дядьком.
    > Чи є Петро сином Ганни?
    < Так.

As in the logic records (core/logic.py), no one acts: a record says a
few facts about named people, and what it asks follows from two or more
of them together, never from one alone. The kinds:

- `born`: four people, three facts of who was born before or after whom,
  joining all four, or in `APART` of the records two facts of two pairs
  that nothing joins: «Оля народилася раніше, ніж Петро. Іван народився
  раніше, ніж Ганна.» Who of two not compared was born earlier, who of
  them first or last, whether one was born before another: by going on
  from one to the next, or «невідомо» where nothing joins them that way.
  Half of the records first say so.
- `kin`: four or five people of one family, three or four facts of who
  is whose mother or father, brother or sister. How one is related to
  another, and whether one is someone's grandmother, uncle, cousin…
  A brother and a sister have the same mother and the same father (as
  their cards say), so a parent of one is a parent of the other; a
  parent's parent is a grandparent, a parent's brother an uncle, a
  child of a parent's sister a cousin. Two with the same mother alone
  are not asked of: they may have different fathers.
- `born` and `kin`, short: three people and two facts — a chain of
  births across a middle one, a grandparent chain, or a parent with
  two children. The same joins with nobody else in the record to keep
  track of, and every question decidable.

These rules are in core/facts/relation.yaml, and core/infer.py joins
the facts.

Each record is drawn from a whole order of births or a whole family
first; it says part of it, asks only what that part decides or leaves
open (`order`, `kin`), and every answer it decides is true of the whole.

The grammar's `relation` section says it: `rule`, `born` (the verb by
gender), `before`, `after`, `earlier`, `first`, `last`, `was_before`;
`kin_is`, `kin_ask`, `kin_answer`, `kin_yesno`, and `kin`: each relation
by gender, in the forms the templates take («{kin[ins]}»), and where a
language tells them apart, by the gender of the one between (Polish
«bratanek», a brother's son, «siostrzeniec», a sister's). A person is a
name in its forms («{b[gen]}»); `the` and `they` are an article and a
pronoun by gender where the language has them. Names alternate by
gender in names.yaml, a man's at an even place, so a record draws its
people by gender in any language.

A fact and a question come in several forms (`Fact.form`,
`Question.form`), each a construction of its own: «Оля народилася
раніше, ніж Петро», «Оля старша за Петра»; «Ганна — мама Олі», «Ганна
є мамою Олі», «Мама Олі — Ганна», and the other way round, «Оля —
донька Ганни» ({inv}: the relation as the other one has it). A
person's facts share one form, the first JOINED of which every language
can join in one sentence (`*_tail`, form by form); a person with one
fact takes any form. The questions: «Хто старший: Оля чи Петро?», «Хто
з них наймолодший?», «Хто Ганна для Івана?» — «Бабуся.» (a form may give
its own answer, as a pair). Forms are drawn apart from the rest of the
record (`_worded`), so what it says and asks stays as drawn.
"""

from __future__ import annotations

import itertools
import random
from collections import Counter
from dataclasses import dataclass, replace
from functools import cache

from nsm.core import infer, together
from nsm.core.names import PEOPLE, gender, person
from nsm.core.realize import Language, capitalized, listed

KINDS = ("born", "kin")
RULES = infer.rules("relation")
RECORDS = 150             # records of each kind
SHORT_RECORDS = 120       # records of each short kind
RULE = 0.5                # how often a born record says its rule first
# how often a born record tells two pairs nothing joins: no one of one
# pair is compared with the other's, so every question across is open
APART = 0.2
RELATIONS = ("parent", "child", "sibling", "grandparent", "grandchild", "aunt", "niece",
             "cousin")
SAID = ("parent", "sibling")      # what a kin record says; the rest follow
INVERSE = {"parent": "child", "sibling": "sibling"}     # a said relation as the other one has it
FORMS = 60                # a form is drawn below this, so it falls evenly on a grammar's 1 to 6
JOINED = 2                # the first forms, which every language joins with a person's others
BORN_ASKS = ("earlier", "first", "last", "was_before")


@dataclass(frozen=True, slots=True)
class Fact:
    a: int                # by place in the record's people
    b: int
    what: str             # born: before, after; kin: parent, sibling (a is b's …)
    form: int = 0         # which of the grammar's forms says it


@dataclass(frozen=True, slots=True)
class Question:
    kind: str             # earlier, first, last, was_before; kin_ask, kin_yesno
    a: int = -1
    b: int = -1
    what: str = ""        # kin_yesno: the relation asked of
    form: int = 0         # which of the grammar's forms asks it


@dataclass(frozen=True, slots=True)
class Record:
    kind: str
    rule: bool
    people: tuple[int, ...]               # the names, by place in the language's names
    facts: tuple[Fact, ...]
    questions: tuple[Question, ...] = ()

    @property
    def genders(self) -> tuple[str, ...]:
        return tuple(map(gender, self.people))


# --- what follows ----------------------------------------------------------

@cache
def known(facts: tuple[Fact, ...]) -> frozenset[infer.Fact]:
    """What the facts say, and what follows from them: (what, a, b),
    a is b's … or born before or after b."""
    return infer.closure(((f.what, f.a, f.b) for f in facts), RULES)


def order(r: Record) -> set[tuple[int, int]]:
    """Who was born before whom, as far as the facts join them: (a, b)
    where a was born before b."""
    return {(a, b) for what, a, b in known(r.facts) if what == "before"}


def ends(r: Record, last: bool = False) -> int | None:
    """The one born first (or last), if the facts tell who: the only one
    nobody is known to be born before (or after)."""
    known = order(r)
    found = [p for p in range(len(r.people))
             if not any((p, q) in known if last else (q, p) in known
                        for q in range(len(r.people)))]
    return found[0] if len(found) == 1 else None


def _kinship(r: Record) -> tuple[list[set[int]], list[set[int]]]:
    """Each one's brothers and sisters, and parents, as far as the facts
    tell."""
    k = known(r.facts)
    people = range(len(r.people))
    return ([set(infer.values(k, "sibling", i)) for i in people],
            [set(infer.subjects(k, "parent", i)) for i in people])


def relations(r: Record, a: int, b: int) -> list[tuple[str, str]]:
    """Every way a is related to b that the facts tell, with the gender
    of the one between where it matters (a niece's parent)."""
    k = known(r.facts)
    found = [(what, "") for what in ("parent", "child", "sibling", "grandparent", "grandchild")
             if (what, a, b) in k]
    # by the parent between, where a language tells them apart: «stryj»,
    # a father's brother, and «wujek», a mother's
    found += [("aunt", r.genders[x]) for x in infer.values(k, "sibling", a)
              if ("parent", x, b) in k]
    found += [("niece", r.genders[x]) for x in infer.values(k, "sibling", b)
              if ("parent", x, a) in k]
    if ("cousin", a, b) in k:
        found.append(("cousin", ""))
    return found


def kin(r: Record) -> dict[tuple[int, int], tuple[str, str]]:
    """How each two people are related, where the facts tell."""
    found = {}
    for a, b in itertools.permutations(range(len(r.people)), 2):
        if ways := relations(r, a, b):
            found[a, b] = ways[0]
    return found


def consistent(r: Record) -> bool:
    """born: nobody born before themselves; kin: nobody related to
    themselves or to another in two ways, nobody with two mothers or two
    fathers."""
    if r.kind == "born":
        return not infer.contradictions(known(r.facts))
    same, parents = _kinship(r)
    return (all(len(relations(r, a, b)) <= 1 for a, b in itertools.permutations(range(len(r.people)), 2))
            and not any(a in parents[a] or a in same[a] or any(a in parents[x] for x in parents[a])
                        for a in range(len(r.people)))
            and all(max(Counter(r.genders[p] for p in ps).values(), default=0) <= 1
                    for ps in parents))


def answer(r: Record, q: Question):
    """born: a person (by place), True or False; kin: a relation and the
    gender between, or True or False; None where the facts do not tell."""
    if q.kind == "earlier":
        known = order(r)
        return q.a if (q.a, q.b) in known else q.b if (q.b, q.a) in known else None
    if q.kind in ("first", "last"):
        return ends(r, q.kind == "last")
    if q.kind == "was_before":
        known = order(r)
        return True if (q.a, q.b) in known else False if (q.b, q.a) in known else None
    found = (relations(r, q.a, q.b) or [None])[0]
    if q.kind == "kin_ask":
        return found
    return None if found is None else found[0] == q.what


# --- the whole a record is drawn from ---------------------------------------

def _family(rng: random.Random) -> tuple[list[int | None], list[str]]:
    """A family of three generations: each one's parent in it (none for
    the eldest), and each one's gender."""
    parent: list[int | None] = [None]
    children = rng.randint(2, 3)
    parent += [0] * children
    for p in range(1, children + 1):
        parent += [p] * rng.choice((0, 1, 1, 2))
    return parent, [rng.choice("mf") for _ in parent]


def related(parent: list[int | None], a: int, b: int) -> str | None:
    """How a is related to b in the whole family; brothers and sisters
    there have both parents the same."""
    def up(i: int) -> int | None:
        return parent[i]

    def sibs(i: int, j: int) -> bool:
        return i != j and up(i) is not None and up(i) == up(j)
    if up(b) == a:
        return "parent"
    if up(a) == b:
        return "child"
    if sibs(a, b):
        return "sibling"
    if up(b) is not None and up(up(b)) == a:
        return "grandparent"
    if up(a) is not None and up(up(a)) == b:
        return "grandchild"
    if up(b) is not None and sibs(a, up(b)):
        return "aunt"
    if up(a) is not None and sibs(up(a), b):
        return "niece"
    if up(a) is not None and up(b) is not None and sibs(up(a), up(b)):
        return "cousin"
    return None


# --- what a record says and asks ------------------------------------------

def _least(rng: random.Random, values, given: Counter):
    """Of the answers a question can get, one given least so far."""
    return min(sorted(values, key=str), key=lambda v: (given[v], rng.random()))


def _born(rng: random.Random, given: dict[str, Counter]) -> Record:
    """Four people born in a drawn order; three facts that join them all,
    each said from either end; three questions of pairs no fact joins
    directly, or of who came first or last. No pair is asked twice: «who
    was born earlier, A or B», then «was A born before B» would ask the
    same order again. The answers are drawn first, each the one given
    least so far; births are drawn until they give those answers of two
    pairs, so the answers stay even. A record of two pairs apart
    (`APART`) leaves every question across open; the draws after it
    make up for its answers."""
    apart = rng.random() < APART
    value = ({"earlier": True, "ends": True, "was_before": None} if apart else
             {name: _least(rng, values, given[name]) for name, values in
              (("earlier", (True, False)), ("ends", (True, False)),
               ("was_before", (True, False, None)))})
    while True:
        r = _births(rng, apart)
        told = {frozenset((f.a, f.b)) for f in r.facts}
        pairs = [p for p in itertools.permutations(range(4), 2) if frozenset(p) not in told]
        groups = {"earlier": [Question("earlier", a, b) for a, b in pairs],
                  "ends": [Question("first"), Question("last")],
                  "was_before": [Question("was_before", a, b) for a, b in pairs]}
        by: dict[str, dict] = {name: {} for name in groups}
        for name, group in groups.items():
            for q in group:
                by[name].setdefault(answer(r, q) is None if name != "was_before"
                                    else answer(r, q), []).append(q)
        both = [(e, w) for e in by["earlier"].get(value["earlier"], ())
                for w in by["was_before"].get(value["was_before"], ())
                if {e.a, e.b} != {w.a, w.b}]
        if both and by["ends"].get(value["ends"]):
            break
    for name in groups:
        given[name][value[name]] += 1
    earlier, before = rng.choice(both)
    asked = [earlier, rng.choice(by["ends"][value["ends"]]), before]
    rng.shuffle(asked)
    return Record("born", r.rule, r.people, r.facts, tuple(asked))


def _births(rng: random.Random, apart: bool = False) -> Record:
    """Four people born in a drawn order and three facts that join them
    all, or (`apart`) two facts of two pairs apart, each said from
    either end; no questions yet."""
    while True:
        if apart:
            first = rng.sample(range(4), 2)
            edges = [tuple(first), tuple(x for x in range(4) if x not in first)]
            break
        edges = rng.sample(list(itertools.combinations(range(4), 2)), 3)
        if len({x for e in edges for x in e}) == 4 and _joined(edges, 4):
            break
    born = rng.sample(range(4), 4)                     # born[i]: when person i was born
    facts = []
    for a, b in edges:
        first, then = (a, b) if born[a] < born[b] else (b, a)
        facts.append(Fact(first, then, "before") if rng.random() < 0.5
                     else Fact(then, first, "after"))
    rng.shuffle(facts)
    people = _named(rng, ["m" if rng.random() < 0.5 else "f" for _ in range(4)])
    # people by place of first mention
    seen = list(dict.fromkeys(x for f in facts for x in (f.a, f.b)))
    facts = [Fact(seen.index(f.a), seen.index(f.b), f.what) for f in facts]
    return Record("born", rng.random() < RULE, tuple(people[i] for i in seen), tuple(facts))


def _joined(edges, n: int) -> bool:
    reach, grown = {0}, True
    while grown:
        more = {y for x, y in edges if x in reach} | {x for x, y in edges if y in reach}
        grown = not more <= reach
        reach |= more
    return len(reach) == n


def _follows(r: Record, f: Fact) -> bool:
    """Whether the other facts of a record already tell this one."""
    rest = Record(r.kind, r.rule, r.people, tuple(x for x in r.facts if x != f))
    return any(what == f.what for what, _ in relations(rest, f.a, f.b))


def _named(rng: random.Random, genders: list[str]) -> list[int]:
    """Names for people of these genders, no two the same."""
    men, women = rng.sample(range(0, PEOPLE, 2), 5), rng.sample(range(1, PEOPLE, 2), 5)
    return [men.pop() if g == "m" else women.pop() for g in genders]


def _kin(rng: random.Random, given: dict[str, Counter]) -> Record:
    """Part of a drawn family: three or four facts of whose mother or
    father, brother or sister someone is, joining four or five people;
    two questions of how two are related that no fact says, one of
    whether one is the other's … (yes or no)."""
    while True:
        parent, genders = _family(rng)
        told = [("parent", parent[c], c) for c in range(len(parent)) if parent[c] is not None]
        told += [("sibling", a, b) for a, b in itertools.permutations(range(len(parent)), 2)
                 if related(parent, a, b) == "sibling"]
        said = rng.sample(told, min(len(told), rng.choice((3, 4))))
        named = list(dict.fromkeys(x for s in said for x in s[1:]))
        if (len({frozenset(s[1:]) for s in said}) < len(said)     # a brother both ways round
                or not 4 <= len(named) <= 5
                or not _joined([(named.index(a), named.index(b)) for _, a, b in said], len(named))):
            continue
        people = _named(rng, [genders[x] for x in named])
        r = Record("kin", False, tuple(people),
                   tuple(Fact(named.index(a), named.index(b), what) for what, a, b in said))
        if any(_follows(r, f) for f in r.facts):
            continue
        found = kin(r)
        direct = {frozenset((f.a, f.b)) for f in r.facts}
        open_ = [(a, b) for (a, b) in found if frozenset((a, b)) not in direct]
        assert all(found[a, b][0] == related(parent, named[a], named[b]) for a, b in found)
        if len(open_) >= 2:
            break
    return Record("kin", False, r.people, r.facts, tuple(_kin_asked(rng, given, found, open_)))


def _kin_asked(rng: random.Random, given: dict[str, Counter], found, open_) -> list[Question]:
    """Two questions of how two are related that no fact says, the
    relation of each given least so far, and one of whether one is the
    other's … (yes or no, as even)."""
    asked = []
    for _ in range(2):
        by = {}
        for a, b in open_:
            if (a, b) not in [(q.a, q.b) for q in asked]:
                by.setdefault(found[a, b][0], []).append((a, b))
        what = _least(rng, by, given["kin_ask"])
        given["kin_ask"][what] += 1
        asked.append(Question("kin_ask", *rng.choice(by[what])))
    a, b = rng.choice(open_)
    truth = found[a, b][0]
    yes = _least(rng, (True, False), given["kin_yesno"])
    given["kin_yesno"][yes] += 1
    other = [x for x in RELATIONS if x != truth]
    asked.append(Question("kin_yesno", a, b, truth if yes else rng.choice(other)))
    rng.shuffle(asked)
    return asked


def _born_short(rng: random.Random, given: dict[str, Counter]) -> Record:
    """Three people born in a drawn order, two facts joining them in a
    chain along that order: who of the two ends was born earlier, and
    who came first or last — every pair joined through the middle one,
    so every answer is decided."""
    born = rng.sample(range(3), 3)                     # born[i]: when person i was born
    facts = []
    for a, b in ((born[0], born[1]), (born[1], born[2])):
        facts.append(Fact(a, b, "before") if rng.random() < 0.5
                     else Fact(b, a, "after"))
    rng.shuffle(facts)
    people = _named(rng, ["m" if rng.random() < 0.5 else "f" for _ in range(3)])
    # people by place of first mention, as in `_births`
    seen = list(dict.fromkeys(x for f in facts for x in (f.a, f.b)))
    facts = [Fact(seen.index(f.a), seen.index(f.b), f.what) for f in facts]
    r = Record("born", rng.random() < RULE, tuple(people[i] for i in seen), tuple(facts))
    first, last = answer(r, Question("first")), answer(r, Question("last"))
    ends = (first, last) if rng.random() < 0.5 else (last, first)
    # the ends' order and who came first or last: no pair asked twice,
    # as in `born` (a `was_before` of the ends would repeat `earlier`)
    asked = [Question("earlier", *ends), Question("first"), Question("last")]
    rng.shuffle(asked)
    return Record("born", r.rule, r.people, r.facts, tuple(asked))


def _kin_short(rng: random.Random, given: dict[str, Counter]) -> Record:
    """Three people and two facts: a grandparent chain (a parent, and
    a parent of that parent) or a parent with two children; two
    questions of how two are related that no fact says, one of whether
    one is the other's … (yes or no), as in `kin`."""
    while True:
        if rng.random() < 0.5:
            parent, said = [None, 0, 1], [("parent", 0, 1), ("parent", 1, 2)]
        else:
            parent, said = [None, 0, 0], [("parent", 0, 1),
                                          ("sibling", 1, 2) if rng.random() < 0.5 else ("sibling", 2, 1)]
        genders = [rng.choice("mf") for _ in range(3)]
        rng.shuffle(said)
        named = list(dict.fromkeys(x for s in said for x in s[1:]))
        people = _named(rng, [genders[x] for x in named])
        r = Record("kin", False, tuple(people),
                   tuple(Fact(named.index(a), named.index(b), what) for what, a, b in said))
        if any(_follows(r, f) for f in r.facts):
            continue
        found = kin(r)
        direct = {frozenset((f.a, f.b)) for f in r.facts}
        open_ = [(a, b) for (a, b) in found if frozenset((a, b)) not in direct]
        assert all(found[a, b][0] == related(parent, named[a], named[b]) for a, b in found)
        if len(open_) >= 2:
            break
    return Record("kin", False, r.people, r.facts, tuple(_kin_asked(rng, given, found, open_)))


def _worded(r: Record, key: str) -> Record:
    """The record with a form drawn for each fact and question, by a draw
    of its own: a person's facts share one, of the JOINED forms where
    they are more than one."""
    rng = random.Random(f"relation:forms:{key}")
    many = Counter(f.a for f in r.facts)
    forms: dict[int, int] = {}
    for f in r.facts:
        forms.setdefault(f.a, rng.randrange(JOINED) if many[f.a] > 1 else rng.randrange(FORMS))
    return replace(r, facts=tuple(replace(f, form=forms[f.a]) for f in r.facts),
                   questions=tuple(replace(q, form=rng.randrange(FORMS)) for q in r.questions))


def made() -> list[Record]:
    """RECORDS of each kind and SHORT_RECORDS of each short kind, the
    answers of each question as even as the facts let them be."""
    out = []
    for kind, draw, count in (("born", _born, RECORDS), ("kin", _kin, RECORDS),
                              ("born_short", _born_short, SHORT_RECORDS),
                              ("kin_short", _kin_short, SHORT_RECORDS)):
        given = {name: Counter() for name in (*BORN_ASKS, "ends", "kin_ask", "kin_yesno")}
        out += [_worded(draw(random.Random(f"relation:{kind}:{i}"), given), f"{kind}:{i}")
                for i in range(count)]
    return out


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made()]


# --- the text -------------------------------------------------------------

def _slots(lang: Language, r: Record, a: int = -1, b: int = -1) -> dict:
    g = lang.relation
    slots = {"they": g.get("they", {}).get("f" if set(r.genders) == {"f"} else "m", "")}
    if a >= 0:
        slots |= {"a": person(lang, r.people[a]), "born": g["born"][r.genders[a]],
                  "the": g.get("the", {}).get(r.genders[a], ""),
                  **{k: g[k][r.genders[a]] for k in ("older", "younger") if k in g}}
    if b >= 0:
        slots |= {"b": person(lang, r.people[b]), "the_b": g.get("the", {}).get(r.genders[b], "")}
    return slots


def forms(found) -> list:
    """A grammar entry's forms: one template, or a list of them."""
    return list(found) if isinstance(found, list) else [found]


def form(found, n: int):
    """The form `n` of a grammar entry: n counts round its forms."""
    found = forms(found)
    return found[n % len(found)]


def said_form(lang: Language, r: Record, f: Fact) -> int:
    """The form a fact is said in: its own, but a relation the same both
    ways round (a sister's sister) is not said the other way round, which
    would be the grammar's first form of the other fact."""
    if r.kind == "kin" and INVERSE[f.what] == f.what and "{inv" in form(lang.relation["kin_is"], f.form):
        return 0
    return f.form


def joins(lang: Language, r: Record, f: Fact) -> bool:
    """Whether a fact's form is said with the others of its person: the
    grammar has its tail."""
    key = f.what if r.kind == "born" else "kin"
    return bool(form(lang.relation.get(f"{key}_tail", ""), said_form(lang, r, f)))


def kin_forms(lang: Language, what: str, gender: str, via: str = "") -> dict:
    """A relation's words for someone of a gender, by the one between
    where the language tells them apart."""
    forms = lang.relation["kin"][what][gender]
    return forms.get(f"via_{via or 'm'}", forms) if "via_m" in forms else forms


def fact(lang: Language, r: Record, f: Fact) -> str:
    return _said(lang, r, [f])


def _said(lang: Language, r: Record, facts: list[Fact], tail: bool = False) -> str:
    """Facts of one person and one relation: with the person, or without
    (`tail`, said once before), the others listed: «раніше, ніж Джулія й
    Галка», «тато Гаріка й Якоба»."""
    g, f = lang.relation, facts[0]
    slots = _slots(lang, r, f.a, f.b)
    if len(facts) > 1:
        each = [person(lang, r.people[x.b]) for x in facts]
        slots["b"] = {case: listed([p[case] for p in each], g["list"]) for case in each[0]}
    key = f.what if r.kind == "born" else "kin"
    template = form(g[f"{key}_tail"] if tail else g[f.what] if r.kind == "born" else g["kin_is"],
                    said_form(lang, r, f))
    if r.kind == "born":
        text = template.format(**slots)
    else:
        text = template.format(kin=kin_forms(lang, f.what, r.genders[f.a]),
                               inv=kin_forms(lang, INVERSE[f.what], r.genders[f.b]), **slots)
    return text if tail else capitalized(text)


def _told(lang: Language, r: Record, f: Fact) -> together.Told:
    """A fact is told with the others of its person: «Тодора народилася
    пізніше, ніж Станіслав, але раніше, ніж Джулія й Галка»; one in a
    form that is not joined, alone."""
    return together.Told(f, f.a if joins(lang, r, f) else f, f.what, f.what != "after")


def said_together(lang: Language, r: Record, facts: list[Fact]) -> str:
    """Facts of one person as one sentence, with its stop."""
    text = together.sentence([_told(lang, r, f) for f in facts], lambda fs: _said(lang, r, fs)[:-1],
                             lambda fs: _said(lang, r, fs, tail=True),
                             lang.relation.get("joined", {}))
    return lang.fill(text + ".")


def _asking(found, n: int) -> tuple[str, str | None]:
    """A question's form, and the answer it takes if its own."""
    chosen = form(found, n)
    return (chosen[0], chosen[1]) if isinstance(chosen, list) else (chosen, None)


def ask(lang: Language, r: Record, q: Question) -> str:
    g = lang.relation
    template, _ = _asking(g[q.kind], q.form)
    if q.kind == "kin_yesno":
        found = (relations(r, q.a, q.b) or [("", "")])[0]
        via = found[1] if found[0] == q.what else ""
        text = template.format(kin=kin_forms(lang, q.what, r.genders[q.a], via),
                               **_slots(lang, r, q.a, q.b))
    else:
        text = template.format(**_slots(lang, r, q.a, q.b))
    return lang.fill(capitalized(text))


def said(lang: Language, r: Record, q: Question, value) -> str:
    if value is None:
        return lang.answers["unknown"]
    if isinstance(value, bool):
        return lang.answers["yes" if value else "no"]
    if r.kind == "born":
        return f"{person(lang, r.people[value])['nom']}."
    what, via = value
    own = _asking(lang.relation[q.kind], q.form)[1]
    text = (own or lang.relation["kin_answer"]).format(kin=kin_forms(lang, what, r.genders[q.a], via),
                                                       **_slots(lang, r, q.a, q.b))
    return lang.fill(text[:1].upper() + text[1:])


def opening(lang: Language, r: Record) -> list[str]:
    """The rule, if the record says it; then the facts, in one line."""
    told = lang.fill(" ".join(s + "." for s in together.sentences(
        [_told(lang, r, f) for f in r.facts], lambda fs: _said(lang, r, fs)[:-1],
        lambda fs: _said(lang, r, fs, tail=True), lang.relation.get("joined"))))
    return ([lang.fill(lang.relation["rule"])] if r.rule else []) + [told]


def render(lang: Language, r: Record) -> str:
    out = opening(lang, r)
    for q in r.questions:
        out.append(f"> {ask(lang, r, q)}")
        out.append(f"< {said(lang, r, q, answer(r, q))}")
    return "\n".join(out)
