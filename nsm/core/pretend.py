"""Pretend records: a fact of the world turned around in a game or a
tale, asked of the text, then of the world.

    У грі, яку вигадали діти, столиця Польщі — Рим.
    > Яка столиця Польщі в цій грі?
    < Рим.
    > А насправді?
    < Варшава.

Lever L2 of docs/proposals/dialogue.md: the chat models answer a story's
question with a sentence of the world («Where is the cup?» — "Megan is a
country…"). A record here holds both sources at once: the text says a
fact of the geography records otherwise — a country's capital, a
city's continent, the language spoken in it — and the question about
the text is answered from the text; then «А насправді?» is answered
from the world, as `known` answers the bare question. The value the
text gives is another the world holds for the same fact, so it is
never the world's own.

Each fact of `RELS`, of every place the geography holds, is told `PER`
times, each in a frame and wordings of its own drawn by the fact. The
grammar's `pretend` section says the frames, the facts, the questions
and the turn to the world; a language with none has no such records.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from nsm.core import geography, known
from nsm.core.realize import Language

RELS = ("capital", "continent", "language")   # facts a text turns around
PER = 2                                       # records a fact of a place


@dataclass(frozen=True, slots=True)
class Pretend:
    rel: str          # which fact
    key: str          # of which place: a country for a capital, else a capital
    fake: str         # the value the text gives it, never the world's
    frame: int        # which story the text tells it in
    ask: int          # which wording asks of the text
    real: int         # which wording turns to the world
    draw: str         # its place in a release


def made() -> list[Pretend]:
    """Every record, the same in every language."""
    out = []
    for rel in RELS:
        values = known.values(rel)
        for key in known.keys(rel):
            right = known.value(rel, key)
            for n in range(PER):
                rng = random.Random(f"pretend/{rel}/{key}/{n}")
                fake = rng.choice([v for v in values if v != right])
                out.append(Pretend(rel, key, fake, rng.randrange(12), rng.randrange(12),
                                   rng.randrange(12), f"pretend:{rel}:{key}:{n}"))
    return out


def stated(lang: Language, r: Pretend, value: str | None = None) -> str:
    """The text: the fact with `value` (the record's own by default), in
    the record's frame."""
    g, geo = lang.pretend, lang.geography
    story = known.variant(g["stories"], r.frame)
    value = r.fake if value is None else value
    template = known.variant(g["said"][r.rel], r.frame)
    if r.rel == "capital":
        text = geography.say(template, tell=story["tell"], country=geo["countries"][r.key],
                             city=geo["cities"][value])
    elif r.rel == "continent":
        text = geography.say(template, tell=story["tell"], city=geo["cities"][r.key],
                             continent=geo["continents"][value])
    else:
        text = geography.say(template, tell=story["tell"], city=geo["cities"][r.key],
                             language=geo["languages"][value])
    return geography.told(lang, text)


def asked(lang: Language, r: Pretend) -> str:
    """The question about the text, which says the text's story."""
    g, geo = lang.pretend, lang.geography
    story = known.variant(g["stories"], r.frame)
    template = known.variant(g["ask"][r.rel], r.ask)
    if r.rel == "capital":
        return geography.told(lang, geography.say(template, story=story["in"],
                                                  country=geo["countries"][r.key]))
    return geography.told(lang, geography.say(template, story=story["in"], city=geo["cities"][r.key]))


def answered(lang: Language, rel: str, value: str) -> str:
    """A value of a fact as an answer: «Рим.», «В Азії.», «Іспанською.»."""
    geo = lang.geography
    if rel == "capital":
        return geography.told(lang, geo["cities"][value]["nom"]) + "."
    return geography.said(lang, geography.Question(rel, ""), value)


def records(lang: Language) -> list[tuple[Pretend, str]]:
    """Each record and its text; none where the grammar has no `pretend`."""
    if not lang.pretend:
        return []
    real = lang.pretend["real"]
    return [(r, "\n".join([stated(lang, r), f"> {asked(lang, r)}", f"< {answered(lang, r.rel, r.fake)}",
                           f"> {known.variant(real, r.real)}", f"< {known.said(lang, r.rel, r.key)}"]))
            for r in made()]
