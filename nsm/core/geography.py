"""Geography records: capitals, continents, languages, compass directions
between cities and rivers, all as they are in the world.

    Варшава — столиця Польщі. Каїр — столиця Єгипту. Єгипет — країна в
    Африці. Польща — країна в Європі. В Єгипті говорять арабською. У
    Польщі говорять польською.
    > На якому континенті лежить Варшава?
    < В Європі.
    > Якою мовою говорять у Каїрі?
    < Арабською.
    > Чи лежить Варшава в Європі?
    < Так.

    Варшава лежить на захід від Каїра. Варшава лежить на схід від
    Парижа.
    > Яке місто лежить далі на схід: Париж чи Каїр?
    < Каїр.
    > Чи лежить Каїр на захід від Парижа?
    < Ні.

    Вісла тече через Варшаву й впадає в Балтійське море. Дніпро тече
    через Київ і впадає в Чорне море. Київ — столиця України.
    > Яка річка тече через Варшаву?
    < Вісла.
    > Через яку країну тече Дніпро?
    < Через Україну.
    > Куди впадає Вісла?
    < У Балтійське море.

As in the science records (core/science.py), no one acts: a record says
facts and asks what follows from them. A city's continent and language
follow from its country: the text says whose capital it is and where
that country is. A direction follows from two: what lies north of what
lies north of a third lies north of it too, and the other way round
lies south. A river that flows through a capital flows through its
country. These rules, and the world's capitals, continents, languages
and rivers, are in core/facts/geography.yaml; core/infer.py joins the
facts. Every fact is so in the world: a city lies north or east of
another only if its latitude or longitude is GAP degrees greater (east
and west only within SPAN degrees, so the other way round the Earth
never makes it true too).

The grammar's `geography` section says the facts and the questions, with
{slot} for a place in its nominative and {slot:case} in another form
(`gen`, `acc`, `in`); `places` names the countries of one language
together; `cities`, `countries`, `continents`, `languages`, `rivers`,
`seas` and `dirs` hold the words.
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache

from nsm.core import infer, together
from nsm.core.realize import Language, capitalized

WORLD = infer.domain("geography")
RULES = infer.rules("geography")
CAPITAL: dict[str, str] = WORLD["capital"]             # country → its capital
CONTINENT: dict[str, str] = WORLD["continent"]
LANGUAGE: dict[str, str] = WORLD["speaks"]
COORDS = {city: (float(lat), float(lon)) for city, (lat, lon) in WORLD["coords"].items()}
RIVERS = {river: tuple(where) for river, where in WORLD["rivers"].items()}
# «Через столицю якої країни тече Ніл?» has two answers in the world, so never asked
CAPITALS_MANY = set(WORLD["many_capitals"])
GAP = 4.0                 # degrees: less is too close to tell on a map
SPAN = 100.0              # degrees of longitude east and west may span
AXES = {"north": (0, 1), "south": (0, -1), "east": (1, 1), "west": (1, -1)}
OPPOSITE = RULES.inverse
PAIRS = 400               # country records: pairs on two continents, drawn
DIRECTIONS = 48           # direction records per axis


@dataclass(frozen=True, slots=True)
class Fact:
    kind: str             # capital, continent, speaks, direction, river
    a: str                # capital: the city; continent, speaks: the country;
    b: str                # direction: a lies `word` of b; river: the river,
    word: str = ""        # through the city b, into the sea `word`


@dataclass(frozen=True, slots=True)
class Question:
    kind: str             # continent, language, in_continent, farther, direction,
    a: str                # through, into, which_river
    b: str = ""
    word: str = ""        # a direction


@dataclass(frozen=True, slots=True)
class Record:
    facts: tuple[Fact, ...]
    questions: tuple[Question, ...]


def lies(word: str, a: str, b: str) -> bool:
    """Whether city a lies `word` of city b in the world."""
    axis, sign = AXES[word]
    if axis and abs(COORDS[a][1] - COORDS[b][1]) > SPAN:
        return False
    return sign * (COORDS[a][axis] - COORDS[b][axis]) >= GAP


def means(f: Fact) -> tuple[infer.Fact, ...]:
    """The facts of core/infer.py a sentence says."""
    if f.kind == "direction":
        return ((f.word, f.a, f.b),)
    if f.kind == "river":
        return (("flows", f.a, f.b), ("into", f.a, f.word))
    return ((f.kind, f.a, f.b),)


@cache
def world() -> frozenset[infer.Fact]:
    """Every fact a sentence can say that is so in the world."""
    found = {("capital", city, country) for country, city in CAPITAL.items()}
    found |= {("continent", c, z) for c, z in CONTINENT.items()}
    found |= {("speaks", c, n) for c, n in LANGUAGE.items()}
    found |= {(w, a, b) for a in COORDS for b in COORDS if a != b for w in AXES if lies(w, a, b)}
    found |= {t for r, (city, sea) in RIVERS.items() for t in (("flows", r, city), ("into", r, sea))}
    return frozenset(found)


def true(f: Fact) -> bool:
    """Whether a fact is so in the world."""
    return set(means(f)) <= world()


@cache
def known(facts: tuple[Fact, ...]) -> frozenset[infer.Fact]:
    """What the facts say, and what follows from them."""
    return infer.closure((t for f in facts for t in means(f)), RULES)


def answer(facts, q: Question) -> str | bool | None:
    """The answer the facts give: a place id, or yes/no as a bool; None
    if they do not give one."""
    k = known(tuple(facts))
    if q.kind in ("continent", "language", "in_continent"):
        said = infer.one(infer.values(k, "speaks" if q.kind == "language" else "continent", q.a))
        if q.kind != "in_continent":
            return said
        return None if said is None else said == q.b
    if q.kind == "direction":
        return infer.holds(k, q.word, q.a, q.b)
    if q.kind == "farther":
        first = infer.holds(k, q.word, q.a, q.b)
        return None if first is None else q.a if first else q.b
    if q.kind == "through":
        return infer.one([x for x in infer.values(k, "flows", q.a) if x in CAPITAL])
    if q.kind == "into":
        return infer.one(infer.values(k, "into", q.a))
    return infer.one(infer.subjects(k, "flows", q.a))


def _yes_first(rng: random.Random) -> bool:
    return rng.random() < 0.5


def _countries(a: str, b: str, variant: int) -> Record:
    """Two capitals, their countries' continents and languages; the
    continent of one city, the language of the other, and whether one
    lies on a continent — its own or the other's, as yes or no by draw."""
    rng = random.Random(f"geography:countries:{a}:{b}:{variant}")
    groups = []
    for kind, table in (("capital", None), ("continent", CONTINENT), ("speaks", LANGUAGE)):
        pair = [Fact(kind, CAPITAL[c], c) if kind == "capital" else Fact(kind, c, table[c])
                for c in (a, b)]
        rng.shuffle(pair)
        groups += pair
    first, second = rng.sample((a, b), 2)
    yes = _yes_first(rng)
    asked = rng.choice((a, b))
    other = b if asked == a else a
    questions = (Question("continent", CAPITAL[first]),
                 Question("language", CAPITAL[second]),
                 Question("in_continent", CAPITAL[asked],
                          CONTINENT[asked] if yes else CONTINENT[other]))
    return Record(tuple(groups), questions)


def _directions(chain: tuple[str, str, str], word: str, variant: int) -> Record:
    """Three cities, each `word` of the next, said either way round; which
    of the first and the last lies farther one way, and whether one lies
    some way of the other — never what a sentence says."""
    rng = random.Random(f"geography:directions:{'-'.join(chain)}:{word}:{variant}")
    facts = []
    for x, y in zip(chain, chain[1:]):
        facts.append(Fact("direction", x, y, word) if rng.random() < 0.5
                     else Fact("direction", y, x, OPPOSITE[word]))
    rng.shuffle(facts)
    a, c = chain[0], chain[-1]
    ends = rng.sample((a, c), 2)
    yes = _yes_first(rng)
    asked = rng.choice((word, OPPOSITE[word]))
    p, q = (a, c) if (asked == word) == yes else (c, a)
    return Record(tuple(facts), (Question("farther", *ends, word=rng.choice((word, OPPOSITE[word]))),
                                 Question("direction", p, q, asked)))


def _rivers(r1: str, r2: str, variant: int) -> Record:
    """Two rivers, the cities they flow through and where they flow, and
    whose capital the first one's city is; the country whose capital the
    first flows through, where the second flows, and the river of the
    second's city. Not "which country does it flow through": the Dnipro
    flows through three."""
    rng = random.Random(f"geography:rivers:{r1}:{r2}:{variant}")
    flows = [Fact("river", r, *RIVERS[r]) for r in (r1, r2)]
    rng.shuffle(flows)
    city = RIVERS[r1][0]
    country = next(c for c, cap in CAPITAL.items() if cap == city)
    facts = (*flows, Fact("capital", city, country))
    questions = [Question("into", r2), Question("which_river", RIVERS[r2][0])]
    if r1 not in CAPITALS_MANY:
        questions.append(Question("through", r1))
    rng.shuffle(questions)
    return Record(facts, tuple(questions))


def chains(word: str) -> list[tuple[str, str, str]]:
    """Every three capitals, each lying `word` of the next."""
    cities = list(COORDS)
    return [(a, b, c) for a in cities for b in cities for c in cities
            if len({a, b, c}) == 3 and lies(word, a, b) and lies(word, b, c) and lies(word, a, c)]


@cache
def _made() -> tuple[Record, ...]:
    """PAIRS pairs of countries on two continents, drawn; DIRECTIONS chains
    per axis, drawn; every two rivers, each way round; no record twice."""
    countries = list(CAPITAL)
    pairs = [(a, b) for i, a in enumerate(countries) for b in countries[i + 1:]
             if CONTINENT[a] != CONTINENT[b]]
    rng = random.Random("geography:pairs")
    out = [_countries(a, b, 0) for a, b in rng.sample(pairs, min(PAIRS, len(pairs)))]
    for word in ("north", "east"):
        found = chains(word)
        rng = random.Random(f"geography:chains:{word}")
        for i, chain in enumerate(rng.sample(found, min(DIRECTIONS, len(found)))):
            out.append(_directions(chain, word, i))
    out += [_rivers(a, b, 0) for a in RIVERS for b in RIVERS if a != b]
    return tuple(dict.fromkeys(out))


def made() -> list[Record]:
    return list(_made())


def iter_records(lang: Language) -> Iterator[tuple[Record, str]]:
    for r in _made():
        yield r, render(lang, r)


def records(lang: Language) -> list[tuple[Record, str]]:
    return list(iter_records(lang))


SLOT = re.compile(r"\{(\w+)(?::(\w+))?\}")


def say(template: str, **places) -> str:
    """A template with its places: {slot} the nominative, {slot:case}
    another form; a place given as a plain string is said as it is."""
    def put(match: re.Match) -> str:
        value = places[match[1]]
        if isinstance(value, str):
            return value
        return value[match[2] or "nom"]
    return SLOT.sub(put, template)


def told(lang: Language, text: str) -> str:
    """A sentence as the text says it: capitalized, then the euphony of
    the language, which reads the start of a sentence («У Польщі»)."""
    return lang.fill(capitalized(text))


def sentence(lang: Language, f: Fact) -> str:
    g = lang.geography
    if f.kind == "capital":
        return say(g["capital"], city=g["cities"][f.a], country=g["countries"][f.b])
    if f.kind == "continent":
        return say(g["continent"], country=g["countries"][f.a],
                   continent=g["continents"][f.b])
    if f.kind == "speaks":
        return say(g["speaks"], country=g["countries"][f.a], language=g["languages"][f.b])
    if f.kind == "direction":
        return say(g["direction"], a=g["cities"][f.a], b=g["cities"][f.b],
                   dir=g["dirs"][f.word])
    return say(g["river"], river=g["rivers"][f.a], city=g["cities"][f.b],
               sea=g["seas"][f.word])


def subject(f: Fact):
    """What facts told in one sentence share: a direction's city, whose
    others it is told with («Рим лежить на північ від Сеула й на південь
    від Лондона»), and a language, whose countries are named together
    («У США та в Австралії говорять англійською»); any other fact is told
    on its own."""
    if f.kind == "direction":
        return f.a, "direction"
    if f.kind == "speaks":
        return "speaks", f.b
    return f


def _told(f: Fact) -> together.Told:
    return together.Told(f, subject(f), f.word)


def _whole(lang: Language, facts: list[Fact]) -> str:
    """The facts of one verb from one subject: one fact, or the countries
    of one language, named together by the grammar's `places`."""
    f = facts[0]
    if f.kind != "speaks" or len(facts) == 1:
        return sentence(lang, f)
    g = lang.geography
    places = g["countries"][f.a]["in"]
    for x in facts[1:]:
        places = g["places"].format(a=places, b=g["countries"][x.a]["in"])
    return say(g["speaks"], country={"in": places}, language=g["languages"][f.b])


def _tail(lang: Language, facts: list[Fact]) -> str:
    g, f = lang.geography, facts[0]
    return say(g["tail"], b=g["cities"][f.b], dir=g["dirs"][f.word])


def said_together(lang: Language, facts: list[Fact]) -> str:
    """Facts from one city as one sentence, with its stop."""
    return told(lang, together.sentence([_told(f) for f in facts],
                                        lambda fs: _whole(lang, fs),
                                        lambda fs: _tail(lang, fs),
                                        lang.geography.get("joined", {}))) + "."


def facts_line(lang: Language, facts) -> str:
    """The facts of a record, the directions from one city in one sentence
    and the countries of one language in one."""
    return " ".join(told(lang, s) + "." for s in together.sentences(
        [_told(f) for f in facts], lambda fs: _whole(lang, fs),
        lambda fs: _tail(lang, fs), lang.geography.get("joined")))


def ask(lang: Language, q: Question) -> str:
    g = lang.geography
    city = lambda key: g["cities"][key]
    if q.kind in ("continent", "language"):
        return say(g[f"ask_{q.kind}"], city=city(q.a))
    if q.kind == "in_continent":
        return say(g["in_continent"], city=city(q.a), continent=g["continents"][q.b])
    if q.kind == "farther":
        return say(g["farther"], a=city(q.a), b=city(q.b), dir=g["dirs"][q.word])
    if q.kind == "direction":
        return say(g["ask_direction"], a=city(q.a), b=city(q.b), dir=g["dirs"][q.word])
    if q.kind in ("through", "into"):
        return say(g[q.kind], river=g["rivers"][q.a])
    return say(g["which_river"], city=city(q.a))


def said(lang: Language, q: Question, value: str | bool) -> str:
    """An answer in words: yes or no, or the place the question asks for."""
    g = lang.geography
    if isinstance(value, bool):
        text = lang.answers["yes" if value else "no"]
    elif q.kind == "continent":
        text = g["continents"][value]["in"]
    elif q.kind == "language":
        text = g["languages"][value]
    elif q.kind == "farther":
        text = g["cities"][value]["nom"]
    elif q.kind == "through":
        text = say(g["through_answer"], country=g["countries"][value])
    elif q.kind == "into":
        text = g["seas"][value]
    else:
        text = g["rivers"][value]
    return told(lang, text).rstrip(".") + "."


def render(lang: Language, r: Record) -> str:
    lines = [facts_line(lang, r.facts)]
    for q in r.questions:
        lines.append(f"> {told(lang, ask(lang, q))}")
        lines.append(f"< {said(lang, q, answer(r.facts, q))}")
    return "\n".join(lines)
