"""About records: what the corpus knows of a thing, a person or a country,
asked with no text.

    > Розкажи про котів.
    < Тварина одного виду. Тварини цього виду малі. Багато людей живуть
      із твариною цього виду у своєму домі. Кіт живий: він росте й
      потребує води.

    > Розкажи про Польщу.
    < Польща — країна в Європі. Столиця Польщі — Варшава, а говорять
      там польською.

    > Розкажи щось цікаве.
    < Дунай тече через Відень і впадає в Чорне море.

    > Чому вночі погано видно?
    < Бо вночі темно, а коли темно, погано видно.

    > Чому трава зелена?
    < Не знаю.

A chat kind (docs/proposals/chat-gaps.md §3, D2). The reply to «tell me
about X» is what the corpus holds about X: a concept card's
explication, as `meaning` says it, then what the worlds say of the
thing in one sentence — what it is made of and what that material does,
else alive or not and what every living thing does (core/science.py);
for a country, its continent, capital and language (core/geography.py).
Two to four sentences: a card whose explication and facts would make
more, or one sentence alone, is not asked about. «Tell me something interesting»
gets one fact of the worlds, every fact once: a capital, a continent, a
language, a river, a thing alive or made of something, a rule of
core/explain.py. «Why» with no text is asked of what the explanations
and the science records answer after a text — a time's effect through
its state, a living thing's trait, what a thing's material does — and
answered as they answer it; a «why» no world answers («Чому трава
зелена?», the grammar's `about.why_unknown`) gets «Не знаю.», as
core/known.py answers what it does not hold.

Each card and country is asked in every wording of the grammar's
`about.ask` — not the bench's own («Що ти знаєш про котів?»), which
asks it unseen — each fact in one drawn of `about.fact`; a quarter of the
questions are typed as people type them (`realize.casual`). A card is
named by its `about` form in the language's definitions («котів»,
"cats", «los gatos», «kotach»): one only where all four languages ask
it. A country by the form `about.country_case` names in the geography
section. `nsm.validate` reads the question back among every one the
grammar can ask and checks the reply is what the card and the worlds
give.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache

from nsm.core import draws, explain, geography, meaning, science, typos
from nsm.core.realize import Language, capitalized, casual, opened

KINDS = ("card", "country", "fact", "why", "why_not")
LINES = (2, 4)             # sentences a reply says, at least and at most
TYPED = 0.25               # how often a question is typed as people type it
ASKS = 3                   # wordings of `about.ask`, each language
FACT_WORDINGS = 3          # wordings of `about.fact`, each language
WHY_UNKNOWN = 8            # «why» questions no world answers, each language
# the cards each of them names, in the order of `about.why_unknown`: «Чому
# трава зелена?» says grass and green, «Чому коти муркочуть?» cats
UNKNOWN_SAYS = (("grass", "green"), ("sea",), (), ("rain",), ("cat",), ("moon", "fall", "earth"), (), ())


@dataclass(frozen=True, slots=True)
class Record:
    kind: str              # one of KINDS
    key: str               # a card id, a country, or a fact (`facts()`)
    wording: int = 0       # which wording of `about.ask` or `about.fact`
    typed: bool = False
    form: int = 0          # a country's or a geography fact's form (core/geography.py)


def variant_list(found: str | list[str]) -> list[str]:
    return [found] if isinstance(found, str) else list(found)


def told(lang: Language, text: str) -> str:
    """A sentence of a reply: capitalized, the euphony, one stop."""
    return lang.fill(capitalized(text)).rstrip(".") + "."


# --- what the worlds say of a thing ----------------------------------------

def living(lang: Language, key: str) -> str:
    """«Кіт живий: він росте й потребує води.»; «М'яч неживий: він не
    росте й не потребує води.»"""
    g = lang.about
    alive = key in science.ALIVE
    said = science.sentence(lang, science.Fact("alive" if alive else "not_alive", key))
    does = [g["does" if alive else "not_does"][t] for t in science.TRAITS]
    joined = does[0]
    for d in does[1:]:
        joined = g["and"].format(a=joined, b=d)
    gender = lang.objects[key]["gender"]
    return told(lang, g["living"].format(said=said, pron=g.get("pron", {}).get(gender, ""),
                                         does=joined))


def material(lang: Language, key: str) -> str:
    """«Олівець зроблений із дерева, а дерево плаває.»"""
    material = science.MADE_OF[key]
    return told(lang, lang.about["made"].format(
        made_of=science.sentence(lang, science.Fact("made_of", key, material)),
        behaves=science.sentence(lang, science.Fact("behaves", what=material))))


def world_of(lang: Language, key: str) -> list[str]:
    """What the worlds say of a card's thing, in one sentence, so the
    thing is named once: what it is made of where the world knows it,
    else whether it is alive."""
    kind = world_ids(key)
    return [material(lang, key)] if kind == ["made"] else [living(lang, key)] if kind else []


def country(lang: Language, key: str, form: int = 0) -> str:
    """«Польща — країна в Європі. Столиця Польщі — Варшава, а говорять
    там польською.», in one of the forms of `about.country`."""
    g = lang.geography
    text = geography.say(geography.form(lang.about["country"], form), country=g["countries"][key],
                         continent=g["continents"][geography.CONTINENT[key]],
                         city=g["cities"][geography.CAPITAL[key]],
                         language=g["languages"][geography.LANGUAGE[key]])
    return " ".join(told(lang, s) for s in split(text))


def split(text: str) -> list[str]:
    """Sentences, each with its stop."""
    out, start = [], 0
    for i, ch in enumerate(text):
        if ch == "." and (i + 1 == len(text) or text[i + 1] == " "):
            out.append(text[start:i + 1].strip())
            start = i + 1
    if text[start:].strip():
        out.append(text[start:].strip())
    return out


# --- what is asked about ---------------------------------------------------

@cache
def cards() -> tuple[str, ...]:
    """The cards asked about: those every language names with an `about`
    form, whose reply has LINES sentences in every language, and named
    in each language's own script: «ASCII» is a name of code, no chat
    kind's word in Ukrainian (nsm/test_language.py)."""
    codes = Language.available()
    named = [_own_script(c) for c in codes]
    found = []
    for e in meaning.entries("en"):
        if e.index or not all(e.id in n for n in named):
            continue
        sizes = {len(n[e.id].lines) for n in named}
        world = len(world_ids(e.id))
        if all(LINES[0] <= s + world <= LINES[1] for s in sizes):
            found.append(e.id)
    return tuple(found)


def _script(text: str) -> set[str]:
    """The scripts of a text's letters: «LATIN», «CYRILLIC»."""
    return {unicodedata.name(c, "").split(" ")[0] for c in text if c.isalpha()}


def _own_script(code: str) -> dict[str, meaning.Entry]:
    """Cards whose `about` form uses the predominant script of this language."""
    named = {e.id: e for e in meaning.entries(code) if e.index == 0 and e.about}
    if not named:
        return {}
    main = Counter(s for e in named.values() for s in _script(e.about)).most_common(1)[0][0]
    return {key: e for key, e in named.items() if _script(e.about) <= {main}}


def world_ids(key: str) -> list[str]:
    """The world sentence a card's thing has, if any: made, or living."""
    if key in science.MADE_OF:
        return ["made"]
    return ["living"] if key in science.ALIVE or key in science.NOT_ALIVE else []


def facts() -> tuple[str, ...]:
    """Every fact «Розкажи щось цікаве.» may get: of the geography world,
    the science world and the rules of explanations, by id."""
    found = [f"{k}:{c}" for c in geography.CAPITAL for k in ("capital", "continent", "speaks")]
    found += [f"river:{r}" for r in geography.RIVERS]
    found += [f"living:{t}" for t in (*science.ALIVE, *science.NOT_ALIVE)]
    found += [f"made:{t}" for t in science.MADE_OF]
    found += [f"rule:{a}:{b}" for a, b in explain.RULES]
    return tuple(found)


def fact(lang: Language, key: str, form: int = 0) -> str:
    """A fact said as one sentence; a geography fact in its `form`."""
    kind, _, rest = key.partition(":")
    if kind in ("capital", "continent", "speaks"):
        f = (geography.Fact("capital", geography.CAPITAL[rest], rest, form=form) if kind == "capital" else
             geography.Fact(kind, rest, (geography.CONTINENT if kind == "continent"
                                         else geography.LANGUAGE)[rest], form=form))
        return told(lang, geography.sentence(lang, f))
    if kind == "river":
        return told(lang, geography.sentence(lang, geography.Fact("river", rest, *geography.RIVERS[rest],
                                                                  form=form)))
    if kind == "living":
        return living(lang, rest)
    if kind == "made":
        return material(lang, rest)
    a, b = rest.split(":")
    return told(lang, explain.sentence(lang, (a, b)))


def made() -> list[Record]:
    """Every card and country in every wording of `about.ask`, every fact
    once in a drawn wording of `about.fact`; a quarter typed."""
    out = []
    for kind, keys in (("card", cards()), ("country", tuple(geography.CAPITAL))):
        for key in keys:
            for n in range(ASKS):
                rng = draws.rng(f"about:{kind}:{key}:{n}")
                out.append(Record(kind, key, n, rng.random() < TYPED, rng.randrange(geography.FORMS)))
    for key in facts():
        rng = draws.rng(f"about:fact:{key}")
        out.append(Record("fact", key, rng.randrange(FACT_WORDINGS), rng.random() < TYPED,
                          rng.randrange(geography.FORMS)))
    # a «why» asked bare, written and typed; one no world answers, «Не знаю.»
    out += [Record("why", key, 0, typed) for key in whys() for typed in (False, True)]
    out += [Record("why_not", str(n), draws.rng(f"about:why_not:{n}:{typed}").randrange(60), typed)
            for n in range(WHY_UNKNOWN) for typed in (False, True)]
    return out


def whys() -> tuple[str, ...]:
    """Every «why» the worlds answer, by id: a time's effect
    (core/explain.py), a living thing's trait or what a thing's material
    does (core/science.py)."""
    return (tuple(f"explain:{a}:{b}:{c}" for a, b, c in explain.chains())
            + tuple(f"science:{k}:{w}" for k, w in science.whys()))


def why(lang: Language, key: str) -> tuple[str, str]:
    """A «why» and its answer, as the explanations and the science
    records ask and answer it after a text, unfilled."""
    kind, *rest = key.split(":")
    return explain.why(lang, *rest) if kind == "explain" else science.why(lang, *rest)


# --- the text ---------------------------------------------------------------

def written(lang: Language, text: str, typed: bool) -> str:
    """A question as the user writes it, or types it: «що ти знаєш про котів»."""
    said = lang.fill(opened(text))
    return casual(said) if typed else said


def about_form(lang: Language, r: Record) -> str:
    if r.kind == "card":
        return next(e.about for e in meaning.entries(lang.code) if e.id == r.key and e.index == 0)
    return lang.geography["countries"][r.key][lang.about["country_case"]]


def question(lang: Language, r: Record) -> str:
    g = lang.about
    if r.kind == "why":
        return written(lang, why(lang, r.key)[0], r.typed)
    if r.kind == "why_not":
        return written(lang, variant_list(g["why_unknown"])[int(r.key)], r.typed)
    if r.kind == "fact":
        return written(lang, variant_list(g["fact"])[r.wording], r.typed)
    return written(lang, variant_list(g["ask"])[r.wording].format(about=about_form(lang, r)), r.typed)


def reply(lang: Language, r: Record) -> str:
    if r.kind == "why":
        return told(lang, why(lang, r.key)[1])
    if r.kind == "why_not":
        found = variant_list(lang.known["dont_know"])
        return found[r.wording % len(found)]
    if r.kind == "fact":
        return fact(lang, r.key, r.form)
    if r.kind == "country":
        return country(lang, r.key, r.form)
    entry = next(e for e in meaning.entries(lang.code) if e.id == r.key and e.index == 0)
    return " ".join([meaning.sentences(lang, entry.lines), *world_of(lang, r.key)])


@cache
def frame(code: str) -> frozenset[str]:
    """The frame words of the questions, which a typed one may slip in
    (core/typos.py): the wordings of `about`, of the explanations' and
    the science records' «why», not a card's or a country's name."""
    lang = Language.load(code)
    g, e, s = lang.about, lang.explain, lang.science
    return typos.steady(lang, typos.vocabulary([g["ask"], g["fact"], g["why_unknown"], e["why"], e["starts"],
                                                e["clauses"], e.get("asks", {}), s["why"],
                                                [t["clause"] for t in s["traits"].values()],
                                                [b["clause"] for b in s["behaves"].values()]]))


def render(lang: Language, r: Record) -> str:
    q = question(lang, r)
    if r.typed:
        q = typos.slipped(q, frame(lang.code), repr(r), typos.lexicon(lang.code), euphonic=lang._euphonic)
    return f"> {q}\n< {reply(lang, r)}"


def iter_records(lang: Language) -> Iterator[tuple[Record, str]]:
    for r in made():
        yield r, render(lang, r)


def records(lang: Language) -> list[tuple[Record, str]]:
    return list(iter_records(lang))
