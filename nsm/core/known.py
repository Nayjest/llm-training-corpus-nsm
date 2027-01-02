"""Known records: a question with no text, as a chat may ask it, answered
from what the corpus knows, or «Не знаю.» where it does not.

    > Яка столиця Польщі?                  > Яка столиця Канади?
    < Варшава.                             < Не знаю.
    > На якому континенті лежить Каїр?     > Котра зараз година?
    < В Африці.                            < Не знаю.

    > Столиця Франції — Рим?               > Яка столиця Франції?
    < Ні, Париж.                           < Париж.
    > Чи Варшава — столиця Польщі?         > А Італії?
    < Так.                                 < Рим.
                                           > А якою мовою там говорять?
                                           < Італійською.

The facts are the geography records' own (`core/facts/geography.yaml`):
a country's capital, the country of a capital, a capital's continent and
language, the river through a capital (`FACTS`). Each fact is asked in
each of its five wordings (`FACT_WORDINGS`), and each once more typed as
people type it: «яка столиця польщі», lower case and with no mark. So a
chat meets a fact however it is put.

A fact is also offered for a yes or no (`check`, the relations of
`CHECKS`), in three wordings: the world's own value or another of the
same relation, half each; a wrong one is answered no and the right one
(the grammar's `known.check_no`). And a fact is followed up (`follow`)
the way `followup` asks of people: the same fact of another place, said
by its name alone («А Італії?», `known.follow`), and half the time one
more question of that place with the place left out («А якою мовою там
говорять?», `known.then`). A quarter of the checks and follow-ups are
typed (`TYPED`).

A country the world does not hold (`ELSEWHERE`, named by the grammar's
`known.elsewhere`) and «now» — the time, the day of the week, the date,
the season — which no text gives, are answered «Не знаю.»: nothing in
the world says them. Questions with no text that other types already ask
(the calendar and the clock from a day or an hour given, what a word
means) stay in those types; a conversation (`core/conversation.py`)
mixes them. One typed question in five has one slip in a word of its
wording, never in a place's name (core/typos.py).
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import cache
from dataclasses import dataclass

from nsm.core import draws, geography, typos
from nsm.core.realize import Language, casual, opened

FACTS = ("capital", "capital_of", "continent", "language", "river")    # a fact asked outright
KINDS = (*FACTS, "check", "follow", "elsewhere", "now")
CHECKS = ("capital", "continent", "language")   # facts offered for a yes or no
# what a follow-up asks of its second place after the fact itself
THEN = {"capital": ("continent", "language"), "capital_of": ("continent", "language"),
        "continent": ("language", "capital_of"), "language": ("continent", "capital_of"),
        "river": ("continent", "language")}
# countries the world does not hold: a capital asked of them is not known
ELSEWHERE = ("canada", "india", "greece", "finland", "switzerland", "belgium", "kenya",
             "indonesia")
NOW = ("time", "day", "date", "season")       # what «now» no text gives
FACT_WORDINGS = 5                             # wordings of each fact, each written and typed
CHECK_WORDINGS = 3                            # wordings of a yes or no, one record each
FOLLOWS = 2                                   # follow-ups from each place, to another each
THEN_SHARE = 0.5                              # how often a follow-up asks once more
WORDINGS = 2                                  # of what is not known
TYPED = 0.25                                  # how often a check or a follow-up is typed


@dataclass(frozen=True, slots=True)
class Record:
    kind: str             # one of KINDS
    key: str = ""         # the country (capital, capital_of, elsewhere), the city
    variant: int = 0      # (continent, language, river), or what of now; the wording
    typed: bool = False   # asked as people type it: lower case, no mark
    rel: str = ""         # check, follow: the fact asked, one of FACTS
    other: str = ""       # check: the value offered; follow: the second place
    then: str = ""        # follow: the fact asked of the second place after, or ""


def country_of(city: str) -> str:
    return next(c for c, capital in geography.CAPITAL.items() if capital == city)


def river_of(city: str) -> str | None:
    return next((r for r, (through, _) in geography.RIVERS.items() if through == city), None)


def keys(rel: str) -> list[str]:
    """The places a fact is asked of: a country for a capital and the
    country of a capital, else a capital (one a river flows through, for
    the river)."""
    countries = sorted(geography.CAPITAL)
    if rel in ("capital", "capital_of"):
        return countries
    return [geography.CAPITAL[c] for c in countries
            if rel != "river" or river_of(geography.CAPITAL[c])]


def value(rel: str, key: str) -> str:
    """The world's answer to a fact of a place, as an id."""
    if rel == "capital":
        return geography.CAPITAL[key]
    if rel == "capital_of":
        return key
    if rel == "continent":
        return geography.CONTINENT[country_of(key)]
    if rel == "language":
        return geography.LANGUAGE[country_of(key)]
    return river_of(key)


def values(rel: str) -> list[str]:
    """Every value a fact takes in the world: what a check may offer."""
    return sorted({value(rel, k) for k in keys(rel)})


def city(rel: str, key: str) -> str:
    """The city a fact of a place is about: a country's capital."""
    return geography.CAPITAL[key] if rel in ("capital", "capital_of") else key


def made() -> list[Record]:
    """Every fact in every wording, written and typed; the checks and the
    follow-ups, drawn each by its own fact; what is not known."""
    return (_asked() + _checks() + _follows()
            + [Record("elsewhere", c, v, typed) for c in ELSEWHERE for v in range(WORDINGS)
               for typed in (False, True)]
            + [Record("now", what, v, typed) for what in NOW for v in range(WORDINGS)
               for typed in (False, True)])


def _asked() -> list[Record]:
    return [Record(rel, k, v, typed) for rel in FACTS for k in keys(rel)
            for v in range(FACT_WORDINGS) for typed in (False, True)]


def _checks() -> list[Record]:
    """Each fact in each wording of a yes or no: the world's value or
    another of the relation, half each."""
    out = []
    for rel in CHECKS:
        for k in keys(rel):
            right = value(rel, k)
            for v in range(CHECK_WORDINGS):
                rng = draws.rng(f"known:check:{rel}:{k}:{v}")
                offered = right if rng.random() < 0.5 else rng.choice(
                    [x for x in values(rel) if x != right])
                out.append(Record("check", k, v, rng.random() < TYPED, rel=rel, other=offered))
    return out


def _follows() -> list[Record]:
    """From each place, the same fact of FOLLOWS others; half of them ask
    once more of the second place."""
    out = []
    for rel in FACTS:
        places = keys(rel)
        for k in places:
            rng = draws.rng(f"known:follow:{rel}:{k}")
            for other in rng.sample([p for p in places if p != k], FOLLOWS):
                then = rng.choice(THEN[rel]) if rng.random() < THEN_SHARE else ""
                out.append(Record("follow", k, rng.randrange(FACT_WORDINGS), rng.random() < TYPED,
                                  rel=rel, other=other, then=then))
    return out


def variant(found: str | list[str], n: int) -> str:
    return found if isinstance(found, str) else found[n % len(found)]


def variant_list(found: str | list[str]) -> list[str]:
    return [found] if isinstance(found, str) else list(found)


def asked(lang: Language, rel: str, key: str, n: int) -> str:
    """A fact of a place in its n-th wording, as the grammar says it."""
    g, geo = lang.known, lang.geography
    if rel == "capital":
        return geography.say(variant(g["capital"], n), country=geo["countries"][key])
    if rel == "capital_of":
        return geography.say(variant(g["capital_of"], n),
                             city=geo["cities"][geography.CAPITAL[key]])
    return geography.say(variant(g[rel], n), city=geo["cities"][key])


def ask(lang: Language, r: Record) -> str:
    """The first question of a record, as the grammar says it."""
    g = lang.known
    if r.kind == "elsewhere":
        return geography.say(variant(g["capital"], r.variant), country=g["elsewhere"][r.key])
    if r.kind == "now":
        return variant(g["now"][r.key], r.variant)
    if r.kind == "check":
        return offered(lang, r.rel, r.key, r.other, r.variant)
    if r.kind == "follow":
        return asked(lang, r.rel, r.key, r.variant)
    return asked(lang, r.kind, r.key, r.variant)


def offered(lang: Language, rel: str, key: str, other: str, n: int) -> str:
    """A fact offered for a yes or no: a place and a value of `rel`."""
    geo = lang.geography
    template = variant(lang.known["check"][rel], n)
    if rel == "capital":
        return geography.say(template, country=geo["countries"][key], city=geo["cities"][other])
    if rel == "continent":
        return geography.say(template, city=geo["cities"][key], continent=geo["continents"][other])
    return geography.say(template, city=geo["cities"][key], language=geo["languages"][other])


def elided(lang: Language, rel: str, key: str) -> str:
    """The same fact of another place, said by its name alone: «А Італії?»."""
    geo, form = lang.geography, lang.known["follow"][rel]
    if rel == "capital":
        return geography.say(form, country=geo["countries"][key])
    return geography.say(form, city=geo["cities"][city(rel, key)])


def answer(lang: Language, r: Record) -> str:
    """The world's answer to a record's first question, said as the
    geography records say it; «Не знаю.» for what the world does not
    hold; yes, or no and the right value, for a check."""
    g = lang.known
    if r.kind in ("elsewhere", "now"):
        # a wording of its own, drawn by the record, not the question's
        return variant(g["dont_know"], draws.rng(f"known:dont_know:{r}").randrange(60))
    if r.kind == "check":
        return checked(lang, r.rel, r.key, r.other)
    return said(lang, r.rel if r.kind == "follow" else r.kind, r.key)


def said(lang: Language, rel: str, key: str) -> str:
    """A fact of a place said as the answer: «Варшава.», «В Африці.»."""
    geo = lang.geography
    if rel == "capital":
        return geography.told(lang, geo["cities"][geography.CAPITAL[key]]["nom"]) + "."
    if rel == "capital_of":
        return geography.told(lang, geography.say(lang.known["capital_of_answer"],
                                                  country=geo["countries"][key])) + "."
    if rel in ("continent", "language"):
        return geography.said(lang, geography.Question(rel, key), value(rel, key))
    return geography.said(lang, geography.Question("which_river", key), river_of(key))


def checked(lang: Language, rel: str, key: str, other: str) -> str:
    """Yes where the value offered is the world's, else no and the right
    one: «Ні, Париж.»."""
    right = value(rel, key)
    if other == right:
        return lang.answers["yes"]
    geo = lang.geography
    name = {"capital": lambda: geo["cities"][right]["nom"],
            "continent": lambda: geo["continents"][right]["in"],
            "language": lambda: geo["languages"][right]}[rel]()
    return geography.told(lang, lang.known["check_no"][rel].format(right=name))


def written(lang: Language, text: str, typed: bool) -> str:
    """A question as a chat gets it: written — capitalized, after an
    opening «¿», then the euphony of the language, which reads the start
    of a sentence («У Римі») — or typed."""
    text = lang.fill(opened(text))
    return casual(text) if typed else text


def question(lang: Language, r: Record) -> str:
    """The first question as the record asks it: written, or typed."""
    return written(lang, ask(lang, r), r.typed)


def turns(lang: Language, r: Record) -> list[tuple[str, str]]:
    """Each question of a record and its answer: one, or a follow-up's
    two or three."""
    first = question(lang, r)
    if r.typed:
        first = typos.slipped(first, frame(lang.code), repr(r), typos.lexicon(lang.code), euphonic=lang._euphonic)
    out = [(first, answer(lang, r))]
    if r.kind == "follow":
        out.append((written(lang, elided(lang, r.rel, r.other), r.typed),
                    said(lang, r.rel, r.other)))
        if r.then:
            place = city(r.rel, r.other)
            key = country_of(place) if r.then == "capital_of" else place
            out.append((written(lang, variant(lang.known["then"][r.then], r.variant), r.typed),
                        said(lang, r.then, key)))
    return out


@cache
def frame(code: str) -> frozenset[str]:
    """The frame words of the questions, which a typed one may slip in
    (core/typos.py): the wordings' own words, not the places'."""
    g = Language.load(code).known
    return typos.steady(Language.load(code),
                        typos.vocabulary([g[k] for k in (*FACTS, "check", "follow", "then", "now") if k in g]))


def render(lang: Language, r: Record) -> str:
    return "\n".join(f"> {q}\n< {a}" for q, a in turns(lang, r))


def iter_records(lang: Language) -> Iterator[tuple[Record, str]]:
    for r in made():
        yield r, render(lang, r)


def records(lang: Language) -> list[tuple[Record, str]]:
    return list(iter_records(lang))
