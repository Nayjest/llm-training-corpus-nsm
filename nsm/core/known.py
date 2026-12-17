"""Known records: a question with no text, as a chat may ask it, answered
from what the corpus knows, or «Не знаю.» where it does not.

    > Яка столиця Польщі?                  > Яка столиця Канади?
    < Варшава.                             < Не знаю.
    > На якому континенті лежить Каїр?     > Котра зараз година?
    < В Африці.                            < Не знаю.

The facts are the geography records' own (`core/facts/geography.yaml`):
a country's capital, the country of a capital, a capital's continent and
language, the river through a capital. Each fact is asked in five
wordings (`FACT_WORDINGS`), so a chat meets it however it is put.
Asked with no text, the answer is the world's. A quarter of the
questions are typed as people type them (`TYPED`): «яка столиця
польщі», lower case and with no mark. A country the world does not hold (`ELSEWHERE`, named
by the grammar's `known.elsewhere`) and «now» — the time, the day of the
week, the date, the season — which no text gives, are answered «Не
знаю.»: nothing in the world says them. Questions with no text that
other types already ask (the calendar and the clock from a day or an
hour given, what a word means) stay in those types; a conversation
(`core/conversation.py`) mixes them.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

from nsm.core import geography
from nsm.core.realize import Language, capitalized, casual

KINDS = ("capital", "capital_of", "continent", "language", "river", "elsewhere", "now")
# countries the world does not hold: a capital asked of them is not known
ELSEWHERE = ("canada", "india", "mexico", "australia", "turkey", "sweden", "norway", "greece")
NOW = ("time", "day", "date", "season")       # what «now» no text gives
FACT_WORDINGS = 5                             # records of each fact, one wording each
WORDINGS = 2                                  # of what is not known
TYPED = 0.25                                  # how often a question is typed as people type it


@dataclass(frozen=True, slots=True)
class Record:
    kind: str             # one of KINDS
    key: str = ""         # the country (capital, capital_of, elsewhere), the city
    variant: int = 0      # (continent, language, river), or what of now
    typed: bool = False   # asked as people type it: lower case, no mark


def country_of(city: str) -> str:
    return next(c for c, capital in geography.CAPITAL.items() if capital == city)


def river_of(city: str) -> str | None:
    return next((r for r, (through, _) in geography.RIVERS.items() if through == city), None)


def made() -> list[Record]:
    """Every question, a share of them typed (`TYPED`), drawn by the
    question itself."""
    return [replace(r, typed=random.Random(repr(r)).random() < TYPED) for r in _made()]


def _made() -> list[Record]:
    countries = sorted(geography.CAPITAL)
    capitals = [geography.CAPITAL[c] for c in countries]
    return ([Record("capital", c, v) for c in countries for v in range(FACT_WORDINGS)]
            + [Record("capital_of", c, v) for c in countries for v in range(FACT_WORDINGS)]
            + [Record("continent", city, v) for city in capitals for v in range(FACT_WORDINGS)]
            + [Record("language", city, v) for city in capitals for v in range(FACT_WORDINGS)]
            + [Record("river", city, v) for city in capitals if river_of(city)
               for v in range(FACT_WORDINGS)]
            + [Record("elsewhere", c, v) for c in ELSEWHERE for v in range(WORDINGS)]
            + [Record("now", what, v) for what in NOW for v in range(WORDINGS)])


def variant(found: str | list[str], n: int) -> str:
    return found if isinstance(found, str) else found[n % len(found)]


def variant_list(found: str | list[str]) -> list[str]:
    return [found] if isinstance(found, str) else list(found)


def ask(lang: Language, r: Record) -> str:
    g, geo = lang.known, lang.geography
    if r.kind in ("capital", "elsewhere"):
        country = (geo["countries"] if r.kind == "capital" else g["elsewhere"])[r.key]
        return geography.say(variant(g["capital"], r.variant), country=country)
    if r.kind == "capital_of":
        return geography.say(variant(g["capital_of"], r.variant),
                             city=geo["cities"][geography.CAPITAL[r.key]])
    if r.kind == "now":
        return variant(g["now"][r.key], r.variant)
    return geography.say(variant(g[r.kind], r.variant), city=geo["cities"][r.key])


def answer(lang: Language, r: Record) -> str:
    """The world's answer, said as the geography records say it; «Не
    знаю.» for what the world does not hold."""
    g, geo = lang.known, lang.geography
    if r.kind in ("elsewhere", "now"):
        return variant(g["dont_know"], r.variant)
    if r.kind == "capital":
        return geography.told(lang, geo["cities"][geography.CAPITAL[r.key]]["nom"]) + "."
    if r.kind == "capital_of":
        return geography.told(lang, geography.say(g["capital_of_answer"],
                                                  country=geo["countries"][r.key])) + "."
    if r.kind == "continent":
        return geography.said(lang, geography.Question("continent", r.key),
                              geography.CONTINENT[country_of(r.key)])
    if r.kind == "language":
        return geography.said(lang, geography.Question("language", r.key),
                              geography.LANGUAGE[country_of(r.key)])
    return geography.said(lang, geography.Question("which_river", r.key), river_of(r.key))


def question(lang: Language, r: Record) -> str:
    """The question as the record asks it: written, or typed."""
    said = capitalized(lang.fill(ask(lang, r)))
    return casual(said) if r.typed else said


def render(lang: Language, r: Record) -> str:
    return f"> {question(lang, r)}\n< {answer(lang, r)}"


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made()]
