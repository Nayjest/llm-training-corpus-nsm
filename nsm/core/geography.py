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

A fact is not tied to one sentence. Each kind of fact has several forms
in the grammar, each its own construction — «Варшава — столиця Польщі»,
«Столицею Польщі є Варшава», «У Польщі столиця — Варшава»; «Варшава
лежить північніше за Київ», «На північ від Києва лежить Варшава»;
«Варшава стоїть на Віслі, що впадає в Балтійське море» — and a record
draws one for each fact (`Fact.form`), so the same fact comes in many
shapes across the records. The facts of a record come in one of three
orders: by kind, by country, or shuffled. Most records list them; some
tell the first one as what is known or read («Відомо, що…», `frames`),
and some give them to two people, a line each (`line`).

A question is asked in one of several forms too (`Question.form`):
the question word in another place, another verb, a request («Скажи,
…»), and kinds that ask any slot of a fact: a country's capital, the
country of a capital, a city's continent or language; a choice of two
(«Ліма лежить в Азії чи в Південній Америці?»); and a follow-up of the
place the question before asked of, the place left out («А якою мовою
там говорять?»). The forms of a kind are a list; a form may give its
own answer, as a pair («На якій річці стоїть Київ?» — «На Дніпрі.»).

The grammar's `geography` section says the facts and the questions, with
{slot} for a place in its nominative and {slot:case} in another form
(`gen`, `acc`, `in`, a river's `on`); {more} is a direction as a
comparative («північніше»); `places` names the countries of one
language together; `cities`, `countries`, `continents`, `languages`,
`rivers`, `seas`, `dirs` and `more` hold the words.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import cache

from nsm.core import infer, together
from nsm.core.names import PEOPLE
from nsm.core.realize import Language, capitalized, opened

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
FORMS = 60                # a form is drawn below this, so it falls evenly on a grammar's 1 to 6
JOINED = 3                # the first forms of a direction, which every language joins with its city's others
ORDERS = ("kind", "country", "shuffled")     # how a country record orders its facts
VOICES = (("", 0.6), ("frame", 0.2), ("dialogue", 0.2))   # who says the facts, and how often
CHOICE = 0.25             # how often a question offers two answers
THEN = 0.35               # how often a question asks again of the place the one before asked of


@dataclass(frozen=True, slots=True)
class Fact:
    kind: str             # capital, continent, speaks, direction, river
    a: str                # capital: the city; continent, speaks: the country;
    b: str                # direction: a lies `word` of b; river: the river,
    word: str = ""        # through the city b, into the sea `word`
    form: int = 0         # which of the grammar's forms says it


@dataclass(frozen=True, slots=True)
class Question:
    kind: str             # continent, language, in_continent, farther, direction,
    a: str                # through, into, which_river; capital (of the country a),
    b: str = ""           # capital_of (the city a), country (the continent of the country a)
    word: str = ""        # a direction
    form: int = 0         # which of the grammar's forms asks it
    style: str = ""       # "": asked outright; "choice": with two answers offered,
                          # the right one and `b`; "then": of the place the question
                          # before asked of, the place left out
    swap: bool = False    # choice: the wrong answer offered first


@dataclass(frozen=True, slots=True)
class Record:
    facts: tuple[Fact, ...]
    questions: tuple[Question, ...]
    # who says the facts: () a list; ("frame", form, person) the first
    # sentence as what is known or read; ("dialogue", person, person)
    # two people, the first half of the sentences each
    voice: tuple = ()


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
def _known(said: frozenset[infer.Fact]) -> frozenset[infer.Fact]:
    return infer.closure(said, RULES)


def known(facts) -> frozenset[infer.Fact]:
    """What the facts say, and what follows from them, whatever forms say them."""
    return _known(frozenset(t for f in facts for t in means(f)))


def country_of(city: str) -> str | None:
    return next((c for c, cap in CAPITAL.items() if cap == city), None)


def answer(facts, q: Question) -> str | bool | None:
    """The answer the facts give: a place id, or yes/no as a bool; None
    if they do not give one."""
    k = known(facts)
    if q.kind in ("continent", "language", "in_continent", "country"):
        said = infer.one(infer.values(k, "speaks" if q.kind == "language" else "continent", q.a))
        if q.kind != "in_continent":
            return said
        return None if said is None else said == q.b
    if q.kind == "capital":
        return infer.one(infer.subjects(k, "capital", q.a))
    if q.kind == "capital_of":
        return infer.one(infer.values(k, "capital", q.a))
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


def _form(rng: random.Random) -> int:
    return rng.randrange(FORMS)


def _voice(rng: random.Random) -> tuple:
    """Who says a record's facts: nobody (a list), the first sentence
    framed as known or read, or two people."""
    roll, kind = rng.random(), ""
    for kind, share in VOICES:
        if roll < share:
            break
        roll -= share
    if kind == "frame":
        return ("frame", _form(rng), rng.randrange(PEOPLE))
    if kind == "dialogue":
        return ("dialogue", *rng.sample(range(PEOPLE), 2))
    return ()


def _ordered(rng: random.Random, facts: list[Fact], country) -> list[Fact]:
    """A country record's facts in one of ORDERS: by kind (capitals, then
    continents, then languages), by country, or shuffled."""
    order = rng.choice(ORDERS)
    if order == "kind":
        return facts
    if order == "country":
        first = [f for f in facts if country(f) == country(facts[0])]
        return first + [f for f in facts if f not in first]
    rng.shuffle(facts)
    return facts


def _asked(rng: random.Random, kind: str, city: str, **kw) -> Question:
    return Question(kind, city, form=_form(rng), **kw)


OF_CITY = ("continent", "language", "capital_of")     # what is asked of a capital


def _then(rng: random.Random, before: Question) -> Question:
    """A question of the city the one before asked of, the city left
    out: «А якою мовою там говорять?»"""
    return _asked(rng, rng.choice([k for k in OF_CITY if k != before.kind]), before.a, style="then")


def _of_city(rng: random.Random, city: str, other: str) -> Question:
    """A question of a capital: its continent, its language or whose
    capital it is; outright, or as a choice with the other city's value
    offered."""
    kind = rng.choice(OF_CITY)
    country, theirs = country_of(city), country_of(other)
    wrong = {"continent": CONTINENT[theirs], "language": LANGUAGE[theirs], "capital_of": theirs}[kind]
    right = {"continent": CONTINENT[country], "language": LANGUAGE[country], "capital_of": country}[kind]
    if wrong != right and rng.random() < CHOICE:
        return _asked(rng, kind, city, b=wrong, style="choice", swap=rng.random() < 0.5)
    return _asked(rng, kind, city)


def _countries(a: str, b: str, variant: int) -> Record:
    """Two capitals, their countries' continents and languages, each fact
    in a form of its own, in one of ORDERS; a question of each city —
    their continent, language or country, outright, as a choice or as a
    follow-up — and whether one lies on a continent, its own or the
    other's, as yes or no by draw; or, instead of one city's question, a
    country's capital or continent."""
    rng = random.Random(f"geography:countries:{a}:{b}:{variant}")
    groups = []
    for kind, table in (("capital", None), ("continent", CONTINENT), ("speaks", LANGUAGE)):
        start = _form(rng)                 # the two of a kind in two forms
        pair = [Fact(kind, CAPITAL[c], c, form=start + k) if kind == "capital"
                else Fact(kind, c, table[c], form=start + k) for k, c in enumerate((a, b))]
        rng.shuffle(pair)
        groups += pair
    facts = _ordered(rng, groups, lambda f: f.b if f.kind == "capital" else f.a)
    first, second = rng.sample((a, b), 2)
    yes = _yes_first(rng)
    asked = rng.choice((a, b))
    other = b if asked == a else a
    one = _of_city(rng, CAPITAL[first], CAPITAL[second])
    roll = rng.random()
    two = (_then(rng, one) if roll < THEN else
           _of_city(rng, CAPITAL[second], CAPITAL[first]) if roll < 0.8 else
           _asked(rng, rng.choice(("capital", "country")), second))
    questions = (one, two, Question("in_continent", CAPITAL[asked],
                                    CONTINENT[asked] if yes else CONTINENT[other], form=_form(rng)))
    return Record(tuple(facts), questions, _voice(rng))


def _directions(chain: tuple[str, str, str], word: str, variant: int) -> Record:
    """Three cities, each `word` of the next, said either way round; which
    of the first and the last lies farther one way, and whether one lies
    some way of the other — never what a sentence says. The facts of one
    city share a form, as they are said in one sentence."""
    rng = random.Random(f"geography:directions:{'-'.join(chain)}:{word}:{variant}")
    facts = []
    for x, y in zip(chain, chain[1:]):
        facts.append(Fact("direction", x, y, word) if rng.random() < 0.5
                     else Fact("direction", y, x, OPPOSITE[word]))
    rng.shuffle(facts)
    # the facts of one city share a form, one every language joins
    many = Counter(f.a for f in facts)
    forms: dict[str, int] = {}
    facts = [replace(f, form=forms.setdefault(f.a, rng.randrange(JOINED) if many[f.a] > 1 else _form(rng)))
             for f in facts]
    a, c = chain[0], chain[-1]
    ends = rng.sample((a, c), 2)
    yes = _yes_first(rng)
    asked = rng.choice((word, OPPOSITE[word]))
    p, q = (a, c) if (asked == word) == yes else (c, a)
    return Record(tuple(facts), (Question("farther", *ends, word=rng.choice((word, OPPOSITE[word])),
                                          form=_form(rng)),
                                 Question("direction", p, q, asked, form=_form(rng))), _voice(rng))


def _rivers(r1: str, r2: str, variant: int) -> Record:
    """Two rivers, the cities they flow through and where they flow, and
    whose capital the first one's city is; the country whose capital the
    first flows through, where the second flows, and the river of the
    second's city. Not "which country does it flow through": the Dnipro
    flows through three."""
    rng = random.Random(f"geography:rivers:{r1}:{r2}:{variant}")
    flows = [Fact("river", r, *RIVERS[r], form=_form(rng)) for r in (r1, r2)]
    rng.shuffle(flows)
    city = RIVERS[r1][0]
    country = next(c for c, cap in CAPITAL.items() if cap == city)
    facts = [*flows, Fact("capital", city, country, form=_form(rng))]
    if rng.random() < 0.5:
        rng.shuffle(facts)
    questions = [Question("into", r2, form=_form(rng)),
                 Question("which_river", RIVERS[r2][0], form=_form(rng))]
    if r1 not in CAPITALS_MANY:
        questions.append(Question("through", r1, form=_form(rng)))
    rng.shuffle(questions)
    return Record(tuple(facts), tuple(questions), _voice(rng))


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


def forms(found) -> list:
    """A grammar entry's forms: one template, or a list of them."""
    return list(found) if isinstance(found, list) else [found]


def form(found, n: int):
    """The form `n` of a grammar entry: n counts round its forms."""
    found = forms(found)
    return found[n % len(found)]


def told(lang: Language, text: str) -> str:
    """A sentence as the text says it: capitalized, then the euphony of
    the language, which reads the start of a sentence («У Польщі»); a
    question that opens with «¿» is capitalized after it."""
    return lang.fill(opened(text) if text[:1] in "¿¡" else capitalized(text))


def _river(g: dict, key: str):
    """A river's forms: its name, or a table of them (`on`: «на Дніпрі»)."""
    value = g["rivers"][key]
    return value if isinstance(value, dict) else {"nom": value}


def sentence(lang: Language, f: Fact) -> str:
    g = lang.geography
    if f.kind == "capital":
        return say(form(g["capital"], f.form), city=g["cities"][f.a], country=g["countries"][f.b])
    if f.kind == "continent":
        return say(form(g["continent"], f.form), country=g["countries"][f.a],
                   continent=g["continents"][f.b])
    if f.kind == "speaks":
        return say(form(g["speaks"], f.form), country=g["countries"][f.a],
                   language=g["languages"][f.b])
    if f.kind == "direction":
        return say(form(g["direction"], f.form), a=g["cities"][f.a], b=g["cities"][f.b],
                   dir=g["dirs"][f.word], more=g.get("more", g["dirs"])[f.word])
    return say(form(g["river"], f.form), river=_river(g, f.a), city=g["cities"][f.b],
               sea=g["seas"][f.word])


def joins(lang: Language, f: Fact) -> bool:
    """Whether a direction's form can be said with others of its city in
    one sentence: the grammar has its `tail`."""
    tails = forms(lang.geography["tail"])
    return bool(form(tails, f.form)) and len(tails) == len(forms(lang.geography["direction"]))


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


def subject_in(lang: Language, f: Fact):
    """`subject`, where the language can join the fact's form."""
    if f.kind == "direction" and not joins(lang, f):
        return f
    return subject(f)


def _told(lang: Language, f: Fact) -> together.Told:
    return together.Told(f, subject_in(lang, f), f.word)


def _whole(lang: Language, facts: list[Fact]) -> str:
    """The facts of one verb from one subject: one fact, or the countries
    of one language, named together by the grammar's `places` in each
    form a country takes."""
    f = facts[0]
    if f.kind != "speaks" or len(facts) == 1:
        return sentence(lang, f)
    g = lang.geography
    named = g["countries"][f.a]
    places = {case: named[case] for case in named if isinstance(named[case], str)}
    for x in facts[1:]:
        places = {case: g["places"].format(a=said, b=g["countries"][x.a].get(case, ""))
                  for case, said in places.items()}
    return say(form(g["speaks"], f.form), country=places, language=g["languages"][f.b])


def _tail(lang: Language, facts: list[Fact]) -> str:
    g, f = lang.geography, facts[0]
    return say(form(g["tail"], f.form), b=g["cities"][f.b], dir=g["dirs"][f.word],
               more=g.get("more", g["dirs"])[f.word])


def said_together(lang: Language, facts: list[Fact]) -> str:
    """Facts from one city as one sentence, with its stop."""
    return told(lang, together.sentence([_told(lang, f) for f in facts],
                                        lambda fs: _whole(lang, fs),
                                        lambda fs: _tail(lang, fs),
                                        lang.geography.get("joined", {}))) + "."


def clauses(lang: Language, facts) -> list[str]:
    """The facts of a record as sentences without their stops, not yet
    capitalized: the directions from one city in one, the countries of
    one language in one."""
    return together.sentences([_told(lang, f) for f in facts], lambda fs: _whole(lang, fs),
                              lambda fs: _tail(lang, fs), lang.geography.get("joined"))


def name_of(lang: Language, i: int) -> str:
    return lang.names[i % len(lang.names)]["name"]


def framed(lang: Language, clause: str, n: int, person: int) -> str:
    """A sentence told as what is known or read: «Як відомо, …», «За
    словами Тараса, …»; {S} the sentence capitalized, after a colon."""
    entry = lang.names[person % len(lang.names)]
    return told(lang, form(lang.geography["frames"], n).format(
        s=clause, S=capitalized(clause), name=entry["name"], gen=entry.get("gen", entry["name"]))) + "."


def lines(lang: Language, facts, voice: tuple = ()) -> list[str]:
    """The lines a record's facts are told in: one line of sentences; the
    first framed; or two people's lines, the first half of the sentences
    each, the first the longer."""
    said = clauses(lang, facts)
    if voice and voice[0] == "frame" and "frames" in lang.geography:
        return [" ".join([framed(lang, said[0], voice[1], voice[2]),
                          *(told(lang, s) + "." for s in said[1:])])]
    sentences = [told(lang, s) + "." for s in said]
    if voice and voice[0] == "dialogue" and "line" in lang.geography and len(sentences) > 1:
        half = (len(sentences) + 1) // 2
        return [lang.geography["line"].format(name=name_of(lang, who), text=" ".join(part))
                for who, part in ((voice[1], sentences[:half]), (voice[2], sentences[half:]))]
    return [" ".join(sentences)]


def facts_line(lang: Language, facts, voice: tuple = ()) -> str:
    """The facts of a record, the directions from one city in one sentence
    and the countries of one language in one, in the lines its voice
    tells them."""
    return "\n".join(lines(lang, facts, voice))


def _asking(entry, n: int) -> tuple[str, str | None]:
    """A question's form and the answer it takes, if its own."""
    chosen = form(entry, n)
    if isinstance(chosen, list):
        return chosen[0], chosen[1]
    return chosen, None


def _offered(lang: Language, q: Question, right: str) -> dict:
    """The two answers a choice offers, in its order: the right one and `b`."""
    g = lang.geography
    table = {"continent": g["continents"], "language": g["languages"],
             "capital_of": g["countries"]}[q.kind]
    x, y = table[right], table[q.b]
    return {"x": y, "y": x} if q.swap else {"x": x, "y": y}


def ask(lang: Language, q: Question, right=None) -> str:
    """A question in its form; a choice offers `right`, the answer, with
    the wrong one."""
    return _question(lang, q, right)[0]


def _question(lang: Language, q: Question, right=None) -> tuple[str, str | None]:
    g = lang.geography
    city = lambda key: g["cities"][key]
    if q.style == "then":
        return _asking(g["then"][q.kind], q.form)
    if q.style == "choice":
        template, own = _asking(g["choice"][q.kind], q.form)
        return say(template, city=city(q.a), **_offered(lang, q, right)), own
    if q.kind in ("continent", "language"):
        template, own = _asking(g[f"ask_{q.kind}"], q.form)
        return say(template, city=city(q.a)), own
    if q.kind == "capital":
        template, own = _asking(g["ask_capital"], q.form)
        return say(template, country=g["countries"][q.a]), own
    if q.kind == "capital_of":
        template, own = _asking(g["ask_capital_of"], q.form)
        return say(template, city=city(q.a)), own
    if q.kind == "country":
        template, own = _asking(g["ask_country"], q.form)
        return say(template, country=g["countries"][q.a]), own
    if q.kind == "in_continent":
        template, own = _asking(g["in_continent"], q.form)
        return say(template, city=city(q.a), continent=g["continents"][q.b]), own
    if q.kind == "farther":
        template, own = _asking(g["farther"], q.form)
        return say(template, a=city(q.a), b=city(q.b), dir=g["dirs"][q.word],
                   more=g.get("more", g["dirs"])[q.word]), own
    if q.kind == "direction":
        template, own = _asking(g["ask_direction"], q.form)
        return say(template, a=city(q.a), b=city(q.b), dir=g["dirs"][q.word],
                   more=g.get("more", g["dirs"])[q.word]), own
    if q.kind in ("through", "into"):
        template, own = _asking(g[q.kind], q.form)
        return say(template, river=_river(g, q.a)), own
    template, own = _asking(g["which_river"], q.form)
    return say(template, city=city(q.a)), own


def said(lang: Language, q: Question, value: str | bool) -> str:
    """An answer in words: yes or no, or the place the question asks for,
    in the form the question's own form takes, if it has one."""
    g = lang.geography
    if isinstance(value, bool):
        text = lang.answers["yes" if value else "no"]
    elif q.kind in ("continent", "country"):
        text = g["continents"][value]["in"]
    elif q.kind == "language":
        text = g["languages"][value]
    elif q.kind in ("farther", "capital"):
        text = g["cities"][value]["nom"]
    elif q.kind == "capital_of":
        text = say(g["capital_of_answer"], country=g["countries"][value])
    elif q.kind == "through":
        text = say(g["through_answer"], country=g["countries"][value])
    elif q.kind == "into":
        text = g["seas"][value]
    elif (own := _question(lang, q, value)[1]) is not None:
        text = say(own, river=_river(g, value))
    else:
        text = _river(g, value)["nom"]
    return told(lang, text).rstrip(".") + "."


def render(lang: Language, r: Record) -> str:
    out = lines(lang, r.facts, r.voice)
    for q in r.questions:
        value = answer(r.facts, q)
        out.append(f"> {told(lang, ask(lang, q, value))}")
        out.append(f"< {said(lang, q, value)}")
    return "\n".join(out)
