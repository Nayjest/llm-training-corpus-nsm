"""History records: dated events, what came first, how many years lay
between two, and what happened before someone was born.

As in the geography records (core/geography.py), no one acts: a record
says facts and asks what follows from them. An events record says three
events with their years, in no order, and asks which of two came first,
how many years passed from one to another, and which came last. A life
record says the year someone was born and three events, at least one
before the birth and one after, and asks which of two came before the
birth, how many years passed from the birth to a later event, and
whether the third event happened before the birth (yes or no by draw,
where the years leave an event on the drawn side).
Every answer follows from the years the text says, and every year is the
year the event was, from this module's table; two events of one year are
never in one record.

The grammar's `history` section says an event (`event`: «{year} року
{said}»), a birth (`born`, its verb by gender in `born_verb`) and the
questions; an event is named by `noun`, its nominative («падіння
Берлінського муру»), or `gen` after «від» and «до». `years` gives the
word for years by plural category (CLDR: «21 рік», «22 роки», «25
років»), `years_phrase` puts number and word together.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

from nsm.core.names import PEOPLE
from nsm.core.realize import Language, capitalized
from nsm.core import draws

EVENTS = {"columbus": 1492, "us_independence": 1776, "telephone": 1876, "car": 1886,
          "flight": 1903, "ww1_end": 1918, "poland_independence": 1918,
          "penicillin": 1928, "ww2_end": 1945, "space": 1961, "moon": 1969,
          "mobile": 1973, "spain_constitution": 1978, "berlin_wall": 1989,
          "ukraine_independence": 1991, "website": 1991, "euro": 2002}
BIRTHS = range(1930, 1996)     # the years someone in a life record was born
TRIPLES = 160                  # events records, from every three events of three years
LIVES = 3                      # life records per name


@dataclass(frozen=True, slots=True)
class Fact:
    kind: str                  # event, born
    what: str                  # the event; for a birth, the index of the name
    year: int
    form: int = 0              # which of the grammar's forms says it


@dataclass(frozen=True, slots=True)
class Question:
    kind: str                  # earlier, between, latest, before_birth, since_birth, yesno
    a: str = ""                # events
    b: str = ""
    form: int = 0              # which of the grammar's forms asks it


@dataclass(frozen=True, slots=True)
class Record:
    facts: tuple[Fact, ...]
    questions: tuple[Question, ...]


def answer(facts, q: Question) -> str | int | bool | None:
    """What the facts give: an event, a number of years, or yes/no; None
    when they do not give it."""
    year = {f.what: f.year for f in facts if f.kind == "event"}
    birth = next((f.year for f in facts if f.kind == "born"), None)
    if q.kind == "latest":
        last = max(year.values(), default=None)
        found = [e for e, y in year.items() if y == last]
        return found[0] if len(found) == 1 else None
    if q.a not in year:
        return None
    if q.kind == "earlier":
        if q.b in year and year[q.a] != year[q.b]:
            return q.a if year[q.a] < year[q.b] else q.b
        return None
    if q.kind == "between":
        return year[q.b] - year[q.a] if q.b in year and year[q.a] < year[q.b] else None
    if birth is None:
        return None
    if q.kind == "before_birth":
        before = [e for e in (q.a, q.b) if e in year and year[e] < birth]
        return before[0] if len(before) == 1 and q.b in year else None
    if q.kind == "since_birth":
        return year[q.a] - birth if year[q.a] > birth else None
    return year[q.a] < birth if year[q.a] != birth else None


def ordered(a: str, b: str) -> tuple[str, str]:
    return (a, b) if EVENTS[a] < EVENTS[b] else (b, a)


def _events(triple: tuple[str, str, str], variant: int) -> Record:
    rng = draws.rng(f"history:events:{'-'.join(triple)}:{variant}")
    facts = [Fact("event", e, EVENTS[e]) for e in triple]
    rng.shuffle(facts)
    pairs = [(x, y) for i, x in enumerate(triple) for y in triple[i + 1:]]
    rng.shuffle(pairs)
    a, b = rng.sample(pairs[0], 2)
    return Record(tuple(facts), (Question("earlier", a, b),
                                 Question("between", *ordered(*pairs[1])),
                                 Question("latest")))


def _life(who: int, rng: random.Random) -> Record:
    birth = rng.choice(BIRTHS)
    first = rng.choice([e for e, y in EVENTS.items() if y < birth])
    then = rng.choice([e for e, y in EVENTS.items() if y > birth])
    free = [e for e, y in EVENTS.items() if y not in (birth, EVENTS[first], EVENTS[then])]
    before = rng.random() < 0.5          # the yes/no answer, by draw where the years allow
    other = rng.choice([e for e in free if (EVENTS[e] < birth) == before]
                       or [e for e in free if (EVENTS[e] < birth) != before])
    facts = [Fact("event", e, EVENTS[e]) for e in (first, then, other)]
    rng.shuffle(facts)
    facts.insert(rng.randrange(4), Fact("born", str(who), birth))
    return Record(tuple(facts), (Question("before_birth", *rng.sample((first, then), 2)),
                                 Question("since_birth", then), Question("yesno", other)))


FORMS = 60                     # a form is drawn below this, so it falls evenly on a grammar's 1 to 6


def _worded(r: Record, key: str) -> Record:
    """The record with a form drawn for each fact and question, by a draw
    of its own, so what it says and asks stays as drawn."""
    rng = draws.rng(f"history:forms:{key}")
    return Record(tuple(replace(f, form=n) for f, n in zip(r.facts, apart(rng, len(r.facts)))),
                  tuple(replace(q, form=rng.randrange(FORMS)) for q in r.questions))


def apart(rng: random.Random, n: int) -> list[int]:
    """n forms, each other than the others wherever a grammar has as many:
    consecutive numbers from a drawn start, in a drawn order."""
    start = rng.randrange(FORMS)
    return [start + k for k in rng.sample(range(n), n)]


def made() -> list[Record]:
    """TRIPLES events records, drawn from every three events of three
    years, and LIVES life records per name; no record twice; each fact
    and question in a form of its own (`_worded`)."""
    return [_worded(r, str(i)) for i, r in enumerate(_made())]


def _made() -> list[Record]:
    names = list(EVENTS)
    triples = [(a, b, c) for i, a in enumerate(names) for j, b in enumerate(names[i + 1:], i + 1)
               for c in names[j + 1:] if len({EVENTS[a], EVENTS[b], EVENTS[c]}) == 3]
    rng = draws.rng("history:triples")
    out = [_events(t, i) for i, t in enumerate(rng.sample(triples, min(TRIPLES, len(triples))))]
    for who in range(PEOPLE):
        rng = draws.rng(f"history:life:{who}")
        out += [_life(who, rng) for _ in range(LIVES)]
    return list(dict.fromkeys(out))


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made()]


def person(lang: Language, what: str) -> dict:
    return lang.names[int(what) % len(lang.names)]


def forms(found) -> list[str]:
    """A grammar entry's forms: one template, or a list of them."""
    return found if isinstance(found, list) else [found]


def form(found, n: int) -> str:
    """The form `n` of a grammar entry, one template or a list: n counts
    round its forms."""
    found = found if isinstance(found, list) else [found]
    return found[n % len(found)]


def sentence(lang: Language, f: Fact) -> str:
    """«1876 року Александер Белл здійснив перший телефонний дзвінок»,
    «Оля народилася 1985 року», «Коли впав Берлінський мур, був 1989 рік»."""
    g = lang.history
    if f.kind == "event":
        return form(g["event"], f.form).format(year=f.year, said=g["events"][f.what]["said"])
    who = person(lang, f.what)
    return form(g["born"], f.form).format(who=who["name"], who_gen=who.get("gen", who["name"]),
                                          born=g["born_verb"][who["gender"]], year=f.year)


def ask(lang: Language, q: Question, facts) -> str:
    g = lang.history
    slots = {}
    for slot in ("a", "b"):
        if event := getattr(q, slot):
            slots |= {slot: g["events"][event]["noun"], f"{slot}_gen": g["events"][event]["gen"],
                      f"{slot}_said": g["events"][event]["said"]}
    if born := next((f for f in facts if f.kind == "born"), None):
        who = person(lang, born.what)
        slots |= {"who": who["name"], "who_gen": who.get("gen", who["name"])}
    return form(g[q.kind], q.form).format(**slots)


def years(lang: Language, n: int) -> str:
    return lang.history["years_phrase"].format(
        n=n, years=lang.history["years"][lang.plural(n)])


def said(lang: Language, q: Question, value) -> str:
    if isinstance(value, bool):
        return lang.answers["yes" if value else "no"]
    text = years(lang, value) if isinstance(value, int) else lang.history["events"][value]["noun"]
    return told(lang, text) + "."


def told(lang: Language, text: str) -> str:
    return lang.fill(capitalized(text))


def render(lang: Language, r: Record) -> str:
    lines = [" ".join(told(lang, sentence(lang, f)) + "." for f in r.facts)]
    for q in r.questions:
        lines.append(f"> {told(lang, ask(lang, q, r.facts))}")
        lines.append(f"< {said(lang, q, answer(r.facts, q))}")
    return "\n".join(lines)
