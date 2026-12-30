"""Transfer records: what holds in one situation and not in another, and
what carries over from one thing to another, and how far.

Four kinds, each with its families:

- `context`: the same words or the same question, two situations, two
  answers, and why. A note says «завтра»; the day it names depends on the
  day it was written (`day`):

      На дверях записка від Олі: «Повернуся завтра». Її написано в понеділок.
      > Коли Оля повернеться?
      < У вівторок.
      > А якби таку саму записку написали в четвер?
      < Тоді в п'ятницю.
      > Чому відповіді різні, хоча слова ті самі?
      < Бо «завтра» — це наступний день після того, як записку написали.

  and the season of one month depends on the half of the Earth a city is
  in (`season`): the text says which half each city is in and that the
  seasons of the two halves are opposite; a month's season in the north
  is the calendar records' (core/calendar.py).

- `analogy`: «Франція : Париж = Польща : ?» from a relation of the world
  — a country and its capital or the other way round (geography.yaml),
  a thing and the kind it is (objects.yaml `kind`), a thing and what it
  is made of (science.yaml). The missing term, asked bare or among three
  options: the right one, the term of the first pair (the answer a copy
  of the pattern gives), and another of the same sort; then what links
  the words of each pair.

- `transfer`: what is known of one thing carries over to another only
  through what decides it. The text says what decides (a thing floats,
  sinks or breaks by its material; grows or needs water by being alive),
  tells it of one thing, then names others that share a feature with it:

      Плаває річ чи тоне, залежить від того, з чого вона зроблена.
      Олівець червоний і зроблений з дерева. Він плаває. Чашка теж
      зроблена з дерева. Коробка теж червона.
      > Чи тоне чашка?
      < Ні: чашка теж з дерева, як і олівець, тож вона плаває.
      > Чи плаває коробка?
      < З цього не скажеш: колір не вирішує, плаває річ чи тоне.

  The thing that shares only a colour or a size is one whose material
  the world does not fix (`may_be`), so «we can't tell» is true of the
  world too. A living family says of a living thing and of one that is
  not alive, and asks of two more: yes through being alive, no through
  not being so. Over the kind yes, no and «can't tell» come about
  equally often.

- `general`: what a few cases say of the next and of all (`sample`):
  some things taken from a basket, all of one colour or one of another;
  are all in it so (yes, all were seen; no, one is not; we can't be sure,
  the rest are unseen), and what the next one probably is. And a rule
  applied to a case (`rule`): all or most of them are so; one taken from
  this basket is so, probably so, or, taken from another, not known.

Every answer is worked out from the world and what the text says, and
`nsm.validate` reads each text back and answers again. The language's
`transfer.yaml` says it all: the article and the pronoun of a thing, the
notes, the halves of the Earth, the analogies and the names of the
relations, what decides what a thing does, the containers and the
answers; things, materials, days, months, seasons, cities and countries
are the words the other records use.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, replace
from functools import cache

from nsm.core import calendar, geography, infer, known, science, yamlio
from nsm.core.names import PEOPLE, gender, person
from nsm.core.realize import LANGS, Language, capitalized
from nsm.lexicon import senses

WORLD = infer.domain("transfer")
WORDS: dict[str, int] = WORLD["words"]           # a word of a note → the days it moves by
EVENTS: dict[str, str] = WORLD["events"]         # what a note says → ahead or back
SOUTH_SHIFT = WORLD["south_shift"]
MAY_BE: dict[str, list[str]] = WORLD["may_be"]
HOLLOW = frozenset(WORLD["hollow"])
BREAKS_ONLY = frozenset(WORLD["breaks_only"])
DECIDES: dict[str, str] = WORLD["decides"]
FEATURES = tuple(WORLD["features"])
WEEK = calendar.WEEK

# the cities beyond the tropics, where the year has the four seasons
NORTH = tuple(sorted(c for c, (lat, _) in geography.COORDS.items() if lat >= WORLD["seasons_beyond"]))
SOUTH = tuple(sorted(c for c, (lat, _) in geography.COORDS.items() if lat <= -WORLD["seasons_beyond"]))
CAPITAL = geography.WORLD["capital"]             # country → its capital

OBJECTS = yamlio.loads((infer.FOLDER.parent / "objects.yaml").read_text(encoding="utf-8"))
PARENT = {o["object"]: o["kind"] for o in OBJECTS if o.get("kind") and o["kind"] != o["object"]}
COLORS = {o["object"]: tuple(o.get("colors", ())) for o in OBJECTS}
NETWORK = senses.network()
HEADS = set(senses.HEADS["noun"])
# the languages with transfer records: a book sense is told only where
# each of them has its word, so every language tells the same records
CODES = tuple(sorted(p.parent.name for p in LANGS.glob("*/transfer.yaml")))


def worded(key: str) -> bool:
    """Whether every language names the thing: as an object of the world
    or by the word of a book sense."""
    return key in COLORS or all(key in senses.words(code) for code in CODES)


def genus(key: str) -> str:
    """The kind a thing is: objects.yaml's, the book sense's, or the one
    the transfer facts put above a kind."""
    sense = NETWORK.get(key)
    found = PARENT.get(key) or (sense.genus if sense and sense.genus not in HEADS else "")
    return found or WORLD["kinds_above"].get(key, "")


def kinds(key: str) -> list[str]:
    """Every kind a thing is, nearest first: a minnow is a fish, and an
    animal."""
    found = []
    while (key := genus(key)) and key not in found:
        found.append(key)
    return found


def above(key: str) -> set[str]:
    """Every kind and material a term stands under: a minnow is a fish
    and an animal; steel is a metal, and made from iron."""
    found, todo = set(), [key]
    while todo:
        k = todo.pop()
        sense = NETWORK.get(k)
        for u in [*kinds(k), *(arg for rel, arg in (sense.relations if sense else ()) if rel == "from")]:
            if u not in found:
                found.add(u)
                todo.append(u)
    return found


# solid things of one material, and their material
MADE_OF = {**science.MADE_OF, **WORLD["made_of"]}
SOLID = {k: m for k, m in MADE_OF.items() if k not in HOLLOW and worded(k)}
GLASS = sorted(k for k, m in MADE_OF.items() if m == "glass" and worded(k))
OPEN = {k: tuple(m) for k, m in MAY_BE.items() if worded(k)}   # a thing whose material the world leaves open


def _alive_pool() -> tuple[tuple[str, ...], tuple[str, ...]]:
    living = set(science.ALIVE)
    lifeless = set(science.NOT_ALIVE) | set(SOLID) | set(OPEN)
    for key, sense in NETWORK.items():
        if sense.pos != "noun" or not worded(key):
            continue
        of = set(kinds(key))
        if of & set(WORLD["alive_kinds"]):
            living.add(key)
        elif of & set(WORLD["not_alive_kinds"]):
            lifeless.add(key)
    return tuple(sorted(living)), tuple(sorted(lifeless - living))


ALIVE, NOT_ALIVE = _alive_pool()


def _pairs() -> dict[str, dict[str, str]]:
    """The first term of each pair of each relation, and its second: a
    country and its capital, a thing and its kind or material, a part and
    its whole, an animal and where it lives."""
    kinds, materials = WORLD["analogy_kinds"], WORLD["analogy_materials"]
    found: dict[str, dict[str, str]] = {"capital": dict(CAPITAL),
                                        "capital_of": {city: c for c, city in CAPITAL.items()},
                                        "kind": {}, "material": {}, "part": {}, "lives": {}}
    for key in sorted({*PARENT, *NETWORK}):
        if not worded(key) or key in kinds or key in materials:
            continue
        sense = NETWORK.get(key)
        g = genus(key)
        if g in kinds and worded(g):
            found["kind"][key] = g
        material = MADE_OF.get(key) or next((a for r, a in (sense.relations if sense else ()) if r == "from"), "")
        if material in materials and worded(material):
            found["material"][key] = material
        for rel, arg in (sense.relations if sense and sense.pos == "noun" else ()):
            if rel == "of" and sense.genus == "part" and worded(arg):
                found["part"][key] = arg
            if rel == "lives" and worded(arg):
                found["lives"][key] = arg
    return found


PAIRS = _pairs()
# what a sample is taken of: a thing one counts, in two colours or more,
# and the containers that hold it
HOLDS: dict[str, list[str]] = WORLD["holds"]
SAMPLED = tuple(sorted(o["object"] for o in OBJECTS if "countable" in o["classes"]
                       and len(o.get("colors", ())) >= 2 and not o.get("generic")
                       and any(o["object"] in held for held in HOLDS.values())))
CONTAINERS = tuple(HOLDS)

KIND_NAMES = ("context", "analogy", "transfer", "general")
COUNTS = {"day": 90, "season": 90, "analogy": 210, "material": 140, "alive": 40, "sample": 120, "rule": 90}
RELATIONS = ("capital", "capital_of", "kind", "material", "part", "lives")
SHARES = {"capital": 0.15, "capital_of": 0.1, "kind": 0.25, "material": 0.2, "part": 0.15, "lives": 0.15}
OPTIONS = 0.6             # how often the missing term is asked among options
WIDTH = 4                 # wordings a template list may have, the most any language gives


@dataclass(frozen=True, slots=True)
class Day:
    who: int              # whose note
    event: str            # what it says will happen or has happened
    word: str             # the word that names the day
    a: int                # the day it was written (0 is Monday)
    b: int                # the other day it might have been written
    frame: int            # which wording the note is told in
    ask: int              # which wording asks
    draw: str


@dataclass(frozen=True, slots=True)
class Season:
    north: str            # a city in the northern half of the Earth
    south: str            # one in the southern
    month: int            # 0 is January
    south_first: bool     # the text names the southern city first
    asked_south: bool     # the first question asks of the southern city
    frame: int
    ask: int
    draw: str


@dataclass(frozen=True, slots=True)
class Analogy:
    rel: str              # capital, capital_of, kind, material
    a: str                # the first pair's first term
    c: str                # the second pair's first term
    options: tuple[str, ...]   # the terms offered, in order; () — none
    shape: int            # how the pairs are written
    ask: int
    draw: str


@dataclass(frozen=True, slots=True)
class Transfer:
    family: str           # material or alive
    does: str             # what the text tells the first thing does: floats, grow…
    a: str                # the thing told of
    b: str                # alive: the thing that is not alive told of; else ""
    feature: str          # material: color or size; alive: ""
    value: str            # material: the first thing's colour, or big or small
    same: str             # material: the thing of the same material; alive: the living one
    like: str             # material: the thing that shares the feature only; alive: the one not alive
    material: str         # material: what the first thing and `same` are made of
    asked: tuple[tuple[str, str], ...]    # (thing, what is asked of it), in order
    draw: str
    other: str = ""       # material: a thing of another material that shares the feature
    other_material: str = ""

    @property
    def tags(self) -> frozenset[str]:
        """The thing and colour pairs the text shows (`release.PROBE` holds
        some out of train), as a story's `shown_traits`."""
        if self.feature != "color":
            return frozenset()
        return frozenset(f"{k}:{self.value}" for k in (self.a, self.like, self.other) if k)


@dataclass(frozen=True, slots=True)
class Sample:
    thing: str
    box: str
    who: int
    total: int            # how many there are
    seen: int             # how many were taken out
    color: str            # the colour of all, or of all but one
    other: str            # the colour of the one that is not; "" — none
    draw: str

    @property
    def tags(self) -> frozenset[str]:
        """The thing and colour pairs the text shows: the one that is not
        of the colour too."""
        return frozenset(f"{self.thing}:{c}" for c in (self.color, self.other) if c)


@dataclass(frozen=True, slots=True)
class Rule:
    thing: str
    box: str
    who: int
    color: str
    most: bool            # «most of them», not «all»
    elsewhere: bool       # the one asked of is taken from another basket
    draw: str

    @property
    def tags(self) -> frozenset[str]:
        return frozenset({f"{self.thing}:{self.color}"})


Record = Day | Season | Analogy | Transfer | Sample | Rule


def kind(r: Record) -> str:
    """The kind a record teaches: context, analogy, transfer, general."""
    return {Day: "context", Season: "context", Analogy: "analogy", Transfer: "transfer",
            Sample: "general", Rule: "general"}[type(r)]


def family(r: Record) -> str:
    return r.family if isinstance(r, Transfer) else type(r).__name__.lower()


# --- the world ----------------------------------------------------------------

def moved(event: str) -> list[str]:
    """The words a note of `event` may say: ahead, of what will happen."""
    ahead = EVENTS[event] == "ahead"
    return [w for w, n in WORDS.items() if (n > 0) == ahead]


def season_in(city: str, month: int) -> int:
    """The season of a month in a city: the calendar's in the north, two
    on in the south."""
    north = calendar.season(month)
    return (north + SOUTH_SHIFT) % calendar.SEASONS if city in SOUTH else north


def term(rel: str, key: str) -> str:
    """The second term of a pair of the relation."""
    return PAIRS[rel][key]


def firsts(rel: str) -> list[str]:
    """Every first term of a pair of the relation."""
    return sorted(PAIRS[rel])


def seconds(rel: str) -> list[str]:
    """Every term the relation may give: what the options are drawn from."""
    return sorted(set(PAIRS[rel].values()))


def fits(rel: str, c: str, option: str) -> bool:
    """Whether an option is right for `c`: its own term, or a kind or a
    material above it (a minnow is a fish and an animal; a chisel is of
    steel, and so of metal)."""
    right = term(rel, c)
    return option == right or option in above(right) or right in above(option)


def behaves(material: str) -> str:
    return science.BEHAVES[material]


def does_of(material: str, what: str) -> bool:
    """Whether a thing of the material does what is asked: floats, sinks
    or breaks easily."""
    if what == "breaks":
        return material in BREAKS_ONLY
    return what == behaves(material) if behaves(material) in (what, science.OPPOSITE.get(what)) else False


def open_answers(key: str, what: str) -> set[bool]:
    """What the materials a thing may be of answer of it: both, where
    nothing in the text can tell."""
    return {does_of(m, what) for m in OPEN.get(key, ())}


def told(r: Transfer, thing: str, what: str) -> bool | None:
    """Whether the text makes `thing` do `what`: through what decides it,
    as the thing told of does, or by its own material; None where the
    thing shares only what decides nothing."""
    if r.family == "alive":
        return thing == r.same           # alive as the one that grows; else not alive as the other
    if thing == r.same:
        return does_of(r.material, what)
    if thing == r.other:
        return does_of(r.other_material, what)
    return None


def sample_all(r: Sample) -> bool | None:
    """Are all of them of the colour: yes once all were seen alike, no once
    one is not, else not known."""
    if r.other:
        return False
    return True if r.seen == r.total else None


# --- drawing ------------------------------------------------------------------

def _day(i: int) -> Day:
    rng = random.Random(f"transfer:day:{i}")
    event = rng.choice(sorted(EVENTS))
    a = rng.randrange(WEEK)
    b = rng.choice([d for d in range(WEEK) if d != a])
    return Day(rng.randrange(PEOPLE), event, rng.choice(moved(event)), a, b, rng.randrange(WIDTH),
               rng.randrange(WIDTH), f"transfer:day:{i}")


def _season(i: int) -> Season:
    rng = random.Random(f"transfer:season:{i}")
    return Season(rng.choice(NORTH), rng.choice(SOUTH), rng.randrange(calendar.YEAR), rng.random() < 0.5,
                  rng.random() < 0.5, rng.randrange(WIDTH), rng.randrange(WIDTH), f"transfer:season:{i}")


def _analogy(i: int) -> Analogy:
    rng = random.Random(f"transfer:analogy:{i}")
    rels, weights = zip(*SHARES.items())
    rel = rng.choices(rels, weights)[0]
    a, c = rng.sample(firsts(rel), 2)
    options: tuple[str, ...] = ()
    # bare only where the first pair's term is no answer too: «кит : тварина
    # = окунь : ?» takes options, a fish being an animal
    if rng.random() < OPTIONS or fits(rel, c, term(rel, a)) and term(rel, a) != term(rel, c):
        right, copied = term(rel, c), term(rel, a)
        wrong = [o for o in seconds(rel) if not fits(rel, c, o)]
        picked = [copied] if copied in wrong else []
        if rel in ("capital", "capital_of"):
            # another place of the same continent, where there is one
            near = [o for o in wrong if o not in picked and _continent(rel, o) == _continent(rel, right)]
            picked.append(rng.choice(near or [o for o in wrong if o not in picked]))
        picked += rng.sample([o for o in wrong if o not in picked], 2 - len(picked))
        options = tuple(rng.sample([right, *picked], 3))
    return Analogy(rel, a, c, options, rng.randrange(WIDTH), rng.randrange(WIDTH), f"transfer:analogy:{i}")


def _continent(rel: str, place: str) -> str:
    country = place if rel == "capital_of" else known.country_of(place)
    return geography.WORLD["continent"][country]


def _asked(rng: random.Random, what: str) -> str:
    """What is asked of a thing: what the first one does, or its opposite."""
    return rng.choice([what, science.OPPOSITE[what]]) if what in science.OPPOSITE else what


def _feature(rng: random.Random, things: list[str]) -> tuple[str, str]:
    """A colour all the things come in, or else a size."""
    shared = set(COLORS.get(things[0], ())).intersection(*(COLORS.get(t, ()) for t in things[1:]))
    if shared and rng.random() < 0.7:
        return "color", rng.choice(sorted(shared))
    return "size", rng.choice(("big", "small"))


def _material(i: int) -> Transfer:
    """A thing of a material that floats or sinks, or of glass: one more
    of its material, one that shares only a colour or a size and whose
    material the world leaves open with both answers, and one of another
    material that shares it too. A hollow thing is asked only whether it
    breaks."""
    rng = random.Random(f"transfer:material:{i}")
    glass = i % 3 == 2
    what = "breaks" if glass else rng.choice(sorted(science.OPPOSITE))
    pool = GLASS if glass else sorted(k for k, m in SOLID.items() if m != "glass")
    a = rng.choice(pool)
    material = MADE_OF[a]
    solid = (lambda k: True) if glass else (lambda k: k not in HOLLOW)
    same = rng.choice([k for k, m in MADE_OF.items() if m == material and k != a and worded(k) and solid(k)]
                      + [k for k, ms in OPEN.items() if material in ms and solid(k)])
    asked_like = what if glass else _asked(rng, what)
    like = rng.choice([k for k in OPEN if k != same and solid(k) and open_answers(k, asked_like) == {True, False}])
    others = [(k, m) for k, m in MADE_OF.items() if m != material and m != "glass" and worded(k) and solid(k)
              and k not in (same, like)]
    others += [(k, m) for k, ms in OPEN.items() if k not in (same, like) and solid(k) for m in ms
               if m != material and m != "glass"]
    other, other_material = rng.choice(sorted(others))
    feature, value = _feature(rng, [a, like, other])
    asked = [(same, what if glass else _asked(rng, what)), (like, asked_like),
             (other, what if glass else _asked(rng, what))]
    rng.shuffle(asked)
    return Transfer("material", behaves(material), a, "", feature, value, same, like, material, tuple(asked),
                    f"transfer:material:{i}", other, other_material)


def _alive(i: int) -> Transfer:
    """A living thing that grows or needs water, a thing not alive that
    does not, and one more of each."""
    rng = random.Random(f"transfer:alive:{i}")
    what = rng.choice(science.TRAITS)
    a, same = rng.sample(ALIVE, 2)
    b, like = rng.sample(NOT_ALIVE, 2)
    asked = [(same, what), (like, what)]
    rng.shuffle(asked)
    return Transfer("alive", what, a, b, "", "", same, like, "", tuple(asked), f"transfer:alive:{i}")


def _sample(i: int) -> Sample:
    """All seen alike, some seen alike, one not alike: in turn."""
    rng = random.Random(f"transfer:sample:{i}")
    thing = rng.choice(SAMPLED)
    total = rng.randint(4, 9)
    case = i % 3
    seen = total if case == 0 else rng.randint(3, total - 1) if case == 1 else rng.randint(3, total)
    color, other = rng.sample(COLORS[thing], 2)
    return Sample(thing, rng.choice([b for b in CONTAINERS if thing in HOLDS[b]]), rng.randrange(PEOPLE), total, seen, color,
                  other if case == 2 else "", f"transfer:sample:{i}")


def _rule(i: int) -> Rule:
    """All, of one from this basket; most, of one from this basket; all or
    most, of one from another: in turn."""
    rng = random.Random(f"transfer:rule:{i}")
    thing = rng.choice(SAMPLED)
    case = i % 3
    return Rule(thing, rng.choice([b for b in CONTAINERS if thing in HOLDS[b]]), rng.randrange(PEOPLE),
                rng.choice(COLORS[thing]),
                case == 1 or (case == 2 and rng.random() < 0.5), case == 2, f"transfer:rule:{i}")


WORDED = ("draw", "frame", "ask", "shape")     # what only words a record, not what it says


def distinct(draw, n: int) -> list:
    """`n` records of a drawer, none saying what one before it says in
    other words: a draw that repeats one gives way to the next."""
    out, seen, i = [], set(), 0
    while len(out) < n:
        r = draw(i)
        key = replace(r, **{f: type(getattr(r, f))() for f in WORDED if hasattr(r, f)})
        if key not in seen:
            seen.add(key)
            out.append(r)
        i += 1
    return out


@cache
def made() -> tuple[Record, ...]:
    """Every record, the same in every language."""
    drawn = [distinct(draw, COUNTS[family]) for family, draw in (
        ("day", _day), ("season", _season), ("analogy", _analogy), ("material", _material),
        ("alive", _alive), ("sample", _sample), ("rule", _rule))]
    # the families in turn, so that the first records of a sample are of each
    return tuple(r for i in range(max(map(len, drawn))) for family in drawn if i < len(family)
                 for r in family[i:i + 1])


# --- the words ----------------------------------------------------------------

def said(lang: Language, text: str) -> str:
    """A sentence as written: a capital, euphony, one space: «У понеділок»."""
    return capitalized(re.sub(" {2,}", " ", lang.fill(capitalized(text.strip()))).strip())


def noun(lang: Language, key: str) -> dict[str, str]:
    """A thing's word: the object's, else the book sense's, in the forms
    these records take (`nom`, `obj`, `pl`) and its gender, m, f or n."""
    if key in lang.objects:
        return lang.objects[key]
    w = senses.word_of(lang.code, key)
    forms = dict(w.forms)
    nom = forms.get("sg.nom") or forms.get("sg") or w.word
    g = w.gender[:1] if w.gender[:1] in ("m", "f", "n") else "n"
    return {"nom": nom, "obj": forms.get("sg.acc") or nom, "pl": forms.get("pl.nom") or forms.get("pl") or nom,
            "gender": g}


def gender_of(lang: Language, key: str) -> str:
    return noun(lang, key)["gender"]


def the(lang: Language, key: str, case: str = "nom") -> str:
    """A thing as the text names it: «чашка», "the cup", «la tasse»."""
    word = noun(lang, key)
    article = lang.transfer["the"].get(word["gender"], "")
    return f"{article} {word.get(case) or word['nom']}".strip()


def it(lang: Language, key: str) -> str:
    return lang.transfer["it"][gender_of(lang, key)]


def by_gender(found, g: str) -> str:
    return found[g] if isinstance(found, dict) else found


def by_answer(found, yes: bool) -> str:
    """A wording the same for yes and no, or one of each: "is not alive
    either"."""
    return found["yes" if yes else "no"] if isinstance(found, dict) else found


def adjective(lang: Language, value: str, key: str, number: str = "sg") -> str:
    """A colour or a size said of a thing: «червона», "red", „rot”."""
    case = lang.transfer["adjective"][number]
    return lang.adjective(value, gender_of(lang, key), case)


def name(lang: Language, i: int, case: str = "nom") -> str:
    forms = person(lang, i)
    return forms.get(case) or forms["nom"]


def on_day(lang: Language, day: int) -> str:
    return lang.transfer["on_day"][day % WEEK]


# context: a note

def note(lang: Language, r: Day) -> str:
    t = lang.transfer
    quote = t["events"][r.event]["quote"].format(word=t["words"][r.word])
    return said(lang, known.variant(t["note"], r.frame).format(
        name=name(lang, r.who), gen=name(lang, r.who, "gen"), quote=capitalized(quote), on=on_day(lang, r.a)))


def day_lines(lang: Language, r: Day) -> list[str]:
    t = lang.transfer
    shift = WORDS[r.word]
    ask = known.variant(t["events"][r.event]["ask"], r.ask).format(name=name(lang, r.who))
    return [note(lang, r),
            f"> {said(lang, ask)}", f"< {said(lang, on_day(lang, r.a + shift))}.",
            f"> {said(lang, known.variant(t['other'], r.ask).format(on=on_day(lang, r.b)))}",
            f"< {said(lang, t['then'].format(on=on_day(lang, r.b + shift)))}",
            f"> {said(lang, known.variant(t['why_day'], r.ask))}",
            f"< {said(lang, t['because_day'][r.word])}"]


# context: the halves of the Earth

def city(lang: Language, key: str, form: str = "nom") -> str:
    return lang.geography["cities"][key][form]


def month(lang: Language, m: int) -> str:
    months = lang.calendar["months"]
    return lang.transfer["in_month"].format(**{case: forms[m] for case, forms in months.items()})


def halves(lang: Language, r: Season) -> str:
    t = lang.transfer
    first, second = (r.south, r.north) if r.south_first else (r.north, r.south)
    half = "south_first" if r.south_first else "north_first"
    return said(lang, known.variant(t["halves"][half], r.frame).format(a=city(lang, first), b=city(lang, second))) \
        + " " + said(lang, known.variant(t["opposite"], r.frame))


def season_word(lang: Language, s: int) -> str:
    """A season as an answer, in the calendar's form `season_form` names:
    «Літо», «L'été»."""
    return lang.calendar["seasons"][lang.transfer.get("season_form", "nom")][s]


def season_lines(lang: Language, r: Season) -> list[str]:
    t = lang.transfer
    first, second = (r.south, r.north) if r.asked_south else (r.north, r.south)
    ask = known.variant(t["season_ask"], r.ask).format(in_city=city(lang, first, "in"), in_month=month(lang, r.month))
    return [halves(lang, r),
            f"> {said(lang, ask)}", f"< {said(lang, season_word(lang, season_in(first, r.month)))}.",
            f"> {said(lang, t['season_other'].format(in_city=city(lang, second, 'in')))}",
            f"< {said(lang, season_word(lang, season_in(second, r.month)))}.",
            f"> {said(lang, known.variant(t['why_season'], r.ask).format(in_month=month(lang, r.month)))}",
            f"< {said(lang, t['because_season'].format(north=city(lang, r.north), south=city(lang, r.south)))}"]


# analogy

def word(lang: Language, rel: str, key: str) -> str:
    """A term of a pair, bare: a country, a city, a thing, a kind, a material."""
    t = lang.transfer
    if rel == "country":
        found = lang.geography["countries"][key]["nom"]
    elif rel == "city":
        found = lang.geography["cities"][key]["nom"]
    elif rel == "material" and key in lang.science["materials"]:
        found = lang.science["materials"][key]["name"]
    else:
        found = noun(lang, key)["nom"]
    for article in t.get("bare", ()):
        if found.startswith(article) and found != article:
            return found[len(article):]
    return found


# what each term of a pair of a relation is
SORTS = {"capital": ("country", "city"), "capital_of": ("city", "country"), "kind": ("thing", "thing"),
         "material": ("thing", "material"), "part": ("thing", "thing"), "lives": ("thing", "thing")}


def pairs(lang: Language, rel: str, a: str, c: str, shape: int) -> str:
    first, second = SORTS[rel]
    # written as it is, with no euphony: «олівець : дерево = ключ : ?»
    return capitalized(known.variant(lang.transfer["analogy"], shape).format(
        a=word(lang, first, a), b=word(lang, second, term(rel, a)), c=word(lang, first, c)))


def offered(lang: Language, rel: str, options: tuple[str, ...]) -> str:
    sort = SORTS[rel][1]
    words = [word(lang, sort, o) for o in options]
    return lang.transfer["or"].format(*words)


def analogy_lines(lang: Language, r: Analogy) -> list[str]:
    t = lang.transfer
    if r.options:
        ask = known.variant(t["missing_of"], r.ask).format(options=offered(lang, r.rel, r.options))
    else:
        ask = known.variant(t["missing"], r.ask)
    return [pairs(lang, r.rel, r.a, r.c, r.shape),
            f"> {said(lang, ask)}", f"< {said(lang, word(lang, SORTS[r.rel][1], term(r.rel, r.c)))}.",
            f"> {said(lang, known.variant(t['linked'], r.ask))}",
            f"< {said(lang, t['relations'][r.rel])}"]


# transfer

def made_of(lang: Language, key: str, material: str, too: bool = False) -> str:
    t = lang.transfer
    g = gender_of(lang, key)
    return t["made_too" if too else "made"].format(thing=the(lang, key), made=by_gender(t["made_form"], g),
                                                   **{"from": lang.science["materials"][material]["from"]})


def does(lang: Language, what: str, yes: bool = True) -> str:
    return lang.transfer["does"][what]["is" if yes else "not"]


def alive(lang: Language, key: str, yes: bool) -> str:
    return by_gender(lang.transfer["alive" if yes else "not_alive"], gender_of(lang, key))


def opening(lang: Language, r: Transfer) -> str:
    """The text: what decides, the thing told of, the others."""
    t = lang.transfer
    lines = [t["decides"][r.does]]
    if r.family == "alive":
        lines.append(t["alive_pair"].format(
            a=the(lang, r.a), a_alive=alive(lang, r.a, True), a_does=does(lang, r.does),
            b=the(lang, r.b), b_alive=alive(lang, r.b, False), b_does=does(lang, r.does, False)))
        lines += [by_answer(t["alive_too"], True).format(thing=the(lang, r.same), alive=alive(lang, r.same, True)),
                  by_answer(t["alive_too"], False).format(thing=the(lang, r.like), alive=alive(lang, r.like, False))]
    else:
        lines.append(feature_made(lang, r.a, r.value, r.material))
        lines.append(t["it_does"].format(it=it(lang, r.a), does=does(lang, r.does)))
        others = [made_of(lang, r.same, r.material, too=True),
                  t["feature_too"].format(thing=the(lang, r.like), value=adjective(lang, r.value, r.like)),
                  feature_made(lang, r.other, r.value, r.other_material)]
        random.Random(r.draw).shuffle(others)
        lines += others
    return " ".join(said(lang, s) + "." for s in lines)


def feature_made(lang: Language, key: str, value: str, material: str) -> str:
    """«Олівець червоний і зроблений з дерева»."""
    t = lang.transfer
    return t["feature_made"].format(thing=the(lang, key), value=adjective(lang, value, key),
                                    made=by_gender(t["made_form"], gender_of(lang, key)),
                                    **{"from": lang.science["materials"][material]["from"]})


def so(lang: Language, key: str, what: str) -> str:
    """«тож вона плаває», „also schwimmt sie”: what follows of a thing."""
    t = lang.transfer
    template = t["does"][what].get("so") or t["so"]
    return template.format(it=it(lang, key), does=does(lang, what))


def own(lang: Language, material: str, what: str) -> str:
    """What a material does, as an answer gives it: «метал тоне», «дерево
    не б'ється легко»."""
    said_as = lang.science["materials"][material]["name"]
    if what == "breaks":
        return lang.transfer["material_does"].format(material=said_as, does=does(lang, "breaks", material in BREAKS_ONLY))
    return lang.transfer["material_does"].format(material=said_as, does=does(lang, behaves(material)))


def asked_of(lang: Language, key: str, what: str) -> str:
    return said(lang, lang.transfer["does"][what]["ask"].format(thing=the(lang, key)))


def transfer_answer(lang: Language, r: Transfer, key: str, what: str) -> str:
    t = lang.transfer
    yes = told(r, key, what)
    if yes is None:
        return said(lang, t["cannot"].format(feature=t["features"][r.feature], decides=t["decides_what"][what]))
    if r.family == "alive":
        shown = r.a if key == r.same else r.b
        return said(lang, t["alive_answer"]["yes" if yes else "no"].format(
            thing=the(lang, key), alive=alive(lang, key, key == r.same), other=the(lang, shown)))
    if key == r.other:
        return said(lang, t["other_answer"]["yes" if yes else "no"].format(
            thing=the(lang, key), own=own(lang, r.other_material, what),
            **{"from": lang.science["materials"][r.other_material]["from"]}))
    slots = {"thing": the(lang, key), "other": the(lang, r.a), "so": so(lang, key, r.does),
             "from": lang.science["materials"][r.material]["from"]}
    return said(lang, t["same_answer"]["yes" if yes else "no"].format(**slots))


def transfer_lines(lang: Language, r: Transfer) -> list[str]:
    out = [opening(lang, r)]
    for key, what in r.asked:
        out += [f"> {asked_of(lang, key, what)}", f"< {transfer_answer(lang, r, key, what)}"]
    return out


# general

def box(lang: Language, key: str, form: str) -> str:
    return lang.transfer["containers"][key][form]


def colored(lang: Language, value: str, key: str, number: str = "sg") -> str:
    return adjective(lang, value, key, number)


def counted(lang: Language, key: str, n: int, case: str = "nom") -> str:
    return lang.counted_word(lang.objects[key], case, n)


def numeral(lang: Language, key: str, n: int, case: str = "obj") -> str:
    return lang.numeral(n, lang.objects[key]["gender"], case)


def slots(lang: Language, key: str, box_key: str, **more) -> dict[str, str]:
    """What the sentences about things in a basket say: the things, the
    basket, and the words that agree with the things («todas», «elles»)."""
    t, w = lang.transfer, lang.objects[key]
    g = w["gender"]
    out = {"thing": w["nom"], "things": w["pl"], "of_things": w.get("genpl") or w["pl"],
           "they": by_gender(t.get("they", ""), g), "every": by_gender(t.get("every", ""), g),
           "one": by_gender(t["one_of"], g)}
    out |= {form: phrase for form, phrase in t["containers"][box_key].items()}
    out.setdefault("of", out["in"])
    return out | more


def by_count(lang: Language, found, n: int) -> str:
    """A wording by the number's plural category, where the verb agrees
    with it: Polish «są cztery», «jest pięć»."""
    return found.get(lang.plural(n), found.get("other")) if isinstance(found, dict) else found


def sample_text(lang: Language, r: Sample) -> str:
    t = lang.transfer
    there = by_count(lang, t["there_are"], r.total).format(**slots(lang, r.thing, r.box,
                                                                   count=counted(lang, r.thing, r.total)))
    said_of = slots(lang, r.thing, r.box, name=name(lang, r.who), n=numeral(lang, r.thing, r.seen),
                    color=colored(lang, r.color, r.thing, "pl"),
                    other=colored(lang, r.other, r.thing) if r.other else "")
    every = r.seen == r.total
    which = ("took_all_one_not" if every else "took_one_not") if r.other else "took_all" if every else "took"
    took = by_gender(t[which], gender(r.who)).format(**said_of)
    return f"{said(lang, there)}. {said(lang, took)}."


def sample_lines(lang: Language, r: Sample) -> list[str]:
    t = lang.transfer
    g = lang.objects[r.thing]["gender"]
    of = slots(lang, r.thing, r.box, name=name(lang, r.who), color=colored(lang, r.color, r.thing, "pl"),
               other=colored(lang, r.other, r.thing) if r.other else "")
    yes = sample_all(r)
    if yes is None:
        answer = t["all_unsure"]
    elif yes:
        answer = by_gender(t["all_yes"], gender(r.who))
    else:
        answer = t["all_no"]
    out = [sample_text(lang, r), f"> {said(lang, t['all_ask'].format(**of))}", f"< {said(lang, answer.format(**of))}"]
    if r.seen < r.total:
        said_next = t["next_mixed" if r.other else "next_same"].format(**of | {"color": colored(lang, r.color, r.thing)})
        out += [f"> {said(lang, by_gender(t['next_ask'], g).format(**of))}", f"< {said(lang, said_next)}"]
    return out


def feminine(lang: Language, value: str) -> str:
    """A colour said of a feminine word, where the language has one:
    Polish «Większość jabłek jest czerwona»."""
    table = lang.declension[lang.properties[value]["type"]]
    g = "f" if "f" in table else next(iter(table))
    return lang.adjective(value, g, lang.transfer["adjective"]["sg"])


def rule_text(lang: Language, r: Rule) -> str:
    t = lang.transfer
    return said(lang, t["most" if r.most else "all"].format(**slots(
        lang, r.thing, r.box, color=colored(lang, r.color, r.thing, "pl"), color_f=feminine(lang, r.color)))) + "."


def rule_ask(lang: Language, r: Rule) -> str:
    t = lang.transfer
    g = lang.objects[r.thing]["gender"]
    one = by_gender(t["one"], g).format(thing=lang.objects[r.thing]["obj"])
    takes = t["takes"].format(**slots(lang, r.thing, r.box, name=name(lang, r.who)) | {
        "thing": one, "from": box(lang, r.box, "from_other" if r.elsewhere else "from")})
    return f"{said(lang, takes)}. {said(lang, by_gender(t['what_color'], g))}"


def rule_answer(lang: Language, r: Rule) -> str:
    t = lang.transfer
    if r.elsewhere:
        return said(lang, t["only_this"].format(about=box(lang, r.box, "about")))
    color = colored(lang, r.color, r.thing)
    return said(lang, t["probably"].format(color=color) if r.most else f"{color}.")


def rule_lines(lang: Language, r: Rule) -> list[str]:
    return [rule_text(lang, r), f"> {rule_ask(lang, r)}", f"< {rule_answer(lang, r)}"]


LINES = {Day: day_lines, Season: season_lines, Analogy: analogy_lines, Transfer: transfer_lines,
         Sample: sample_lines, Rule: rule_lines}


def render(lang: Language, r: Record) -> str:
    return "\n".join(LINES[type(r)](lang, r))


# what a language's transfer.yaml must say, and of what each part speaks
NEEDS = {"the": "genders", "it": "genders", "adjective": ("sg", "pl"), "on_day": None, "note": None,
         "words": tuple(WORDS), "events": tuple(EVENTS), "other": None, "then": None, "why_day": None,
         "because_day": tuple(WORDS), "in_month": None, "halves": ("north_first", "south_first"),
         "opposite": None, "season_ask": None, "season_other": None, "why_season": None,
         "because_season": None, "analogy": None, "or": None, "missing": None, "missing_of": None,
         "linked": None, "relations": RELATIONS, "made": None, "made_too": None, "made_form": None,
         "feature_made": None, "it_does": None, "feature_too": None, "does": tuple(DECIDES),
         "decides": tuple(DECIDES), "decides_what": tuple(w for w, d in DECIDES.items() if d == "material"),
         "features": FEATURES, "cannot": None, "same_answer": ("yes", "no"), "other_answer": ("yes", "no"),
         "so": None, "material_does": None, "alive": None, "not_alive": None,
         "alive_pair": None, "alive_too": None, "alive_answer": ("yes", "no"), "containers": CONTAINERS,
         "there_are": None, "took": None, "took_all": None, "took_one_not": None, "took_all_one_not": None, "one_of": None,
         "all_ask": None, "all_yes": None, "all_unsure": None, "all_no": None, "next_ask": None,
         "next_same": None, "next_mixed": None, "all": None, "most": None, "takes": None, "one": None,
         "what_color": None, "only_this": None, "probably": None}


def problems(lang: Language) -> list[str]:
    """What the language's transfer.yaml lacks: a part, a key of a part,
    a form for a gender of the things it names; none for a language with
    no transfer records."""
    t = lang.transfer
    if not t:
        return []
    named = {*SAMPLED, *SOLID, *GLASS, *OPEN, *ALIVE, *NOT_ALIVE}
    genders = {gender_of(lang, k) for k in named}
    found = []
    for key, parts in NEEDS.items():
        if key not in t:
            found.append(f"transfer: {key} missing")
        elif parts == "genders" and not genders <= set(t[key]):
            found.append(f"transfer: {key} lacks a gender of {sorted(genders - set(t[key]))}")
        elif isinstance(parts, tuple) and not set(parts) <= set(t[key]):
            found.append(f"transfer: {key} lacks {sorted(set(parts) - set(t[key]))}")
    if len(t.get("on_day", ())) != WEEK:
        found.append("transfer: on_day is not the seven days")
    return found


def iter_records(lang: Language):
    """Each record and its text, in order; a text said twice once only.
    None where the language has no `transfer.yaml`."""
    if not lang.transfer:
        return
    seen = set()
    for r in made():
        text = render(lang, r)
        if text not in seen:
            seen.add(text)
            yield r, text


def records(lang: Language) -> list[tuple[Record, str]]:
    return list(iter_records(lang))
