"""Estimate records: a number rounded; a sum, a price or a time
estimated; how big a number is; the estimate set against the exact
value.

    Округлити число до десятків — це замінити його найближчим числом, яке закінчується нулем; до сотень — двома нулями, до тисяч — трьома. Число, що лежить рівно посередині, округлюють у більший бік: 45 до десятків — це 50.
    > Округли 4638 до сотень.
    < 4600.
    > Число 347 ближче до 300 чи до 400?
    < До 300.
    > Яке найбільше ціле число при округленні до десятків дає 350?
    < 354.

    Микола вибрав у магазині три речі. Вони коштують 38, 12 і 147 гривень.
    > Округли ціни до десятків. Скільки приблизно коштують усі три речі разом?
    < Приблизно 200 гривень: 40 + 10 + 150 = 200.
    > У Миколи є 250 гривень. Чи вистачить йому грошей?
    < Так: разом це приблизно 200 гривень.
    > Скільки точно коштують усі три речі? На скільки це відрізняється від оцінки?
    < 197 гривень: на 3 гривні менше за оцінку.

To estimate is to round the numbers, then to work with the round ones:
a sum of prices, the parts of a trip, a product. Every estimate says
the arithmetic it stands for («40 + 10 + 150 = 200»), and the exact
value is set against it. The kinds:

- `round`: a number rounded to tens, hundreds or thousands; which of
  the two round numbers around it is nearer. Half of the records first
  say the rule (a number halfway is rounded up); they alone ask the
  least or the greatest whole number that rounds to a round one.
- `calc`: three numbers added, two added, one taken from another or
  two multiplied, each rounded to tens or hundreds and the estimate
  worked out; whether someone's result can be right (the exact one, or
  one a digit off: ten times more or less, which the estimate shows);
  the exact value and how far the estimate is from it.
- `shop`: someone picks three things in a shop; about what they cost
  together, whether the money they have is enough or about how much
  change they get, the exact cost and how far the estimate is from it.
  The money is the language's own, the same numbers in each: the
  record does not say what the things are, so no price is too low or
  too high for them.
- `time`: a trip in three parts, on foot, by bus or by train, on foot;
  about how long it takes, about when one who sets out at a given time
  gets there, how long it takes exactly and how far the estimate is.
- `magnitude`: which of four numbers, each ten times the one before,
  is nearest to a number, to a product, or to how many seconds,
  minutes or hours an hour, a day, a week or a year has.

Numbers are written in digits as the number records write them
(`numbers.whole`); money and minutes take the word the number's plural
category asks (`Language.plural`), in the case the template needs.
An estimate is never the exact value; no number is halfway except in a
record that says the rule; enough or not, the estimate and the exact
value agree, with room between them and the money one has; a result
called close is within twice the estimate either way.

The grammar's `estimate` section says it: `rule`, `units` (tens,
hundreds, thousands as a question names them), `times` (the sign of a
product), `or`, the questions and their answers; `ways` and `far` (more
or less, of a difference and of a result far off); `money` and
`minutes` by case and plural category; `parts` of a trip; `at` a time
of day, by the hour where the language says one hour otherwise
(«об 11:00»); `facts`, each a question of how many units a span has.
A template by the gender of the one it names (`m`, `f`) where the
language says it so.
"""

from __future__ import annotations

import functools
import math
import random
from collections import Counter
from dataclasses import dataclass, replace

from nsm.core.names import PEOPLE, gender, person
from nsm.core.numbers import MINUS, whole
from nsm.core import draws, realize
from nsm.core.realize import Language, capitalized

KINDS = ("round", "calc", "shop", "time", "magnitude")
RECORDS = 60              # records of each kind
UNITS = {10: "ten", 100: "hundred", 1000: "thousand"}
# round: the numbers rounded to each unit, at least and at most
SPAN = {10: (101, 999), 100: (101, 9999), 1000: (1001, 99999)}
# calc: the numbers of each shape, the unit they are rounded to
SHAPES = {"add3": ("add", 3, (21, 199), 10), "add2": ("add", 2, (101, 999), 100),
          "sub10": ("sub", 2, (21, 199), 10), "sub100": ("sub", 2, (101, 999), 100),
          "mul": ("mul", 2, (11, 99), 10)}
CLOSE = (3, 4)            # calc: the exact value within 3/4 to 4/3 of the estimate
WALK = (6, 24)            # minutes on foot, at each end of a trip
RIDES = {"bus": (11, 39), "train": (31, 89)}
STARTS = tuple(range(8 * 60, 10 * 60 + 31, 30))      # 8:00 … 10:30, minutes of the day
NOTES = (100, 200, 500, 1000, 2000, 5000)            # shop: the money one hands over
FACTS = {"seconds_hour": (60, 60), "minutes_day": (24, 60), "seconds_day": (24, 60, 60),
         "hours_week": (7, 24), "minutes_week": (7, 24, 60), "seconds_week": (7, 24, 60, 60),
         "hours_year": (365, 24), "minutes_year": (365, 24, 60)}
CHOICES = 4               # magnitude: the numbers to choose from


@dataclass(frozen=True, slots=True)
class Question:
    kind: str                     # round: to, nearer, least, most; calc: estimate, check,
                                  # exact; shop: about, enough, change, exact; time: about,
                                  # arrive, exact; magnitude: nearest, product, units
    n: int = 0                    # the number rounded, or rounded to; a result someone has;
                                  # the money one has or hands over; the minute one sets out
    unit: int = 0                 # round: 10, 100 or 1000
    terms: tuple[int, ...] = ()   # product: the two numbers
    options: tuple[int, ...] = () # magnitude: the numbers to choose from, smallest first
    fact: str = ""                # units: one of FACTS


@dataclass(frozen=True, slots=True)
class Record:
    kind: str
    rule: bool = False            # round: the rule said first
    op: str = "add"               # calc: add, sub or mul; shop and time add
    terms: tuple[int, ...] = ()   # calc: the numbers; shop: the prices; time: the minutes
    unit: int = 10                # calc, shop, time: what each number is rounded to
    person: int = -1              # calc: who has a result; shop, time: who buys, who goes
    ride: str = ""                # time: bus or train
    questions: tuple[Question, ...] = ()

    @property
    def gender(self) -> str:
        return gender(self.person)


# --- the arithmetic -------------------------------------------------------------

def rounded(n: int, unit: int) -> int:
    """To the nearest multiple of the unit; halfway, up."""
    return (n + unit // 2) // unit * unit


def leading(n: int) -> int:
    """Rounded to its first digit: 612 → 600, 48 → 50, 96 → 100."""
    return rounded(n, 10 ** (len(str(n)) - 1))


def worked(op: str, terms) -> int:
    terms = list(terms)
    if op == "add":
        return sum(terms)
    if op == "sub":
        return terms[0] - terms[1]
    return math.prod(terms)


def estimated(r: Record) -> int:
    """The numbers rounded, then worked out."""
    return worked(r.op, (rounded(t, r.unit) for t in r.terms))


def exact(r: Record) -> int:
    return worked(r.op, r.terms)


def close(n: int, estimate: int) -> bool:
    """A result the estimate cannot tell from right: within twice the
    estimate either way."""
    return estimate <= 2 * n and n <= 2 * estimate


def nearest(options, target: int) -> int:
    return min(options, key=lambda o: abs(o - target))


def answer(r: Record, q: Question):
    """A number, True or False."""
    if q.kind in ("to", "nearer"):
        return rounded(q.n, q.unit)
    if q.kind == "least":
        return q.n - q.unit // 2
    if q.kind == "most":
        return q.n + q.unit // 2 - 1
    if q.kind in ("estimate", "about"):
        return estimated(r)
    if q.kind == "check":
        return close(q.n, estimated(r))
    if q.kind == "exact":
        return exact(r)
    if q.kind == "enough":
        return estimated(r) <= q.n
    if q.kind == "change":
        return q.n - estimated(r)
    if q.kind == "arrive":
        return q.n + estimated(r)
    if q.kind == "nearest":
        return nearest(q.options, q.n)
    if q.kind == "product":
        return nearest(q.options, math.prod(q.terms))
    return nearest(q.options, math.prod(FACTS[q.fact]))


# --- drawing a record -------------------------------------------------------------

def _least(rng: random.Random, sides: dict, given: Counter):
    """Of the sides a question can take here, one given least so far,
    and one of those on it."""
    least = min(given[s] for s in sides if sides[s])
    side = rng.choice(sorted((s for s in sides if sides[s] and given[s] == least), key=str))
    given[side] += 1
    return side, rng.choice(sides[side])


def _side(i: int) -> bool:
    """Yes and no in turn."""
    return i % 2 == 0


def _plain(rng: random.Random, low: int, high: int, unit: int) -> int:
    """A number from low to high that is neither round nor halfway."""
    while True:
        n = rng.randint(low, high)
        if n % unit not in (0, unit // 2):
            return n


def _to(rng: random.Random, unit: int, halfway: bool) -> Question:
    n = _plain(rng, *SPAN[unit], unit)
    if halfway:
        n = n - n % unit + unit // 2
    return Question("to", n, unit)


def _round(rng: random.Random, i: int, given: Counter, seen: set) -> Record:
    rule = i % 2 == 0
    units = {u: [u] for u in UNITS}

    def unit(kind: str) -> int:
        return _least(rng, {(kind, u): [u] for u in units}, given)[1]

    while True:
        first = _to(rng, unit("to"), rule and rng.random() < 1 / 3)
        u = unit("nearer")
        nearer = Question("nearer", _plain(rng, *SPAN[u], u), u)
        if rule:
            u = unit("bound")
            last = Question("least" if i % 4 == 0 else "most", rng.randrange(2, SPAN[u][1] // u) * u, u)
        else:
            last = _to(rng, unit("to"), False)
        asked = (first, nearer, last)
        if asked not in seen:
            break
    seen.add(asked)
    return Record("round", rule, questions=asked)


def _terms(rng: random.Random, shape: str) -> tuple[int, ...]:
    op, many, (low, high), unit = SHAPES[shape]
    terms = [_plain(rng, low, high, unit) for _ in range(many)]
    if op == "sub":
        terms.sort(reverse=True)
    return tuple(terms)


def _fair(r: Record) -> bool:
    """The estimate is not the exact value, and not far from it."""
    est, ex = estimated(r), exact(r)
    return est > 0 and est != ex and CLOSE[0] * est <= CLOSE[1] * ex and CLOSE[0] * ex <= CLOSE[1] * est


def _calc(rng: random.Random, i: int, given: Counter, seen: set) -> Record:
    shape = list(SHAPES)[i % len(SHAPES)]
    op, _, _, unit = SHAPES[shape]
    while True:
        r = Record("calc", op=op, terms=_terms(rng, shape), unit=unit, person=rng.randrange(PEOPLE))
        if _fair(r) and r.terms not in seen:
            break
    seen.add(r.terms)
    ex = exact(r)
    claim = ex if _side(i // len(SHAPES)) else rng.choice([ex * 10] + ([ex // 10] if ex >= 20 else []))
    return replace(r, questions=(Question("estimate"), Question("check", claim), Question("exact")))


def _shop(rng: random.Random, i: int, given: Counter, seen: set) -> Record:
    unit = 100 if i % 3 == 2 else 10
    low, high = (101, 999) if unit == 100 else (11, 199)
    while True:
        r = Record("shop", terms=tuple(_plain(rng, low, high, unit) for _ in range(3)), unit=unit,
                   person=rng.randrange(PEOPLE))
        est, ex = estimated(r), exact(r)
        if abs(est - ex) < 2 or r.terms in seen:
            continue
        if i % 2 == 0:            # enough, yes and no in turn
            yes = _side(i // 2)
            have = [m for m in range(5 * unit, 2 * est + 1, 5 * unit)
                    if (m >= max(est, ex) + unit if yes else m <= min(est, ex) - unit)]
            ask = Question("enough", rng.choice(have)) if have else None
        else:
            notes = [m for m in NOTES if max(est, ex) + unit <= m <= 4 * est]
            ask = Question("change", rng.choice(notes)) if notes else None
        if ask:
            break
    seen.add(r.terms)
    return replace(r, questions=(Question("about"), ask, Question("exact")))


def _time(rng: random.Random, i: int, given: Counter, seen: set) -> Record:
    ride = list(RIDES)[i % len(RIDES)]
    while True:
        terms = (_plain(rng, *WALK, 10), _plain(rng, *RIDES[ride], 10), _plain(rng, *WALK, 10))
        r = Record("time", terms=terms, person=rng.randrange(PEOPLE), ride=ride)
        if estimated(r) != exact(r) and terms not in seen:
            break
    seen.add(terms)
    start = Question("arrive", STARTS[i // len(RIDES) % len(STARTS)])
    return replace(r, questions=(Question("about"), start, Question("exact")))


def _options(rng: random.Random, answer: int, given: Counter) -> tuple[int, ...]:
    """Four numbers, each ten times the one before, the answer among them
    at a place given least so far; none less than one."""
    places = {p: [p] for p in range(CHOICES)
              if answer % 10 ** p == 0 and answer // 10 ** p >= 1}
    _, place = _least(rng, places, given)
    low = answer // 10 ** place
    return tuple(low * 10 ** k for k in range(CHOICES))


def _magnitude(rng: random.Random, i: int, given: Counter, seen: set) -> Record:
    while True:
        n = rng.randint(1001, 99999)
        terms = (rng.randint(101, 999), rng.randint(11, 99))
        est = leading(terms[0]) * leading(terms[1])
        if (7 * leading(n) <= 10 * n <= 14 * leading(n) and 7 * est <= 10 * math.prod(terms) <= 14 * est
                and (n, terms) not in seen):
            break
    seen.add((n, terms))
    fact = list(FACTS)[i % len(FACTS)]
    return Record("magnitude", questions=(
        Question("nearest", n, options=_options(rng, leading(n), given)),
        Question("product", terms=terms, options=_options(rng, est, given)),
        Question("units", fact=fact, options=_options(rng, leading(math.prod(FACTS[fact])), given))))


@functools.cache
def made() -> tuple[Record, ...]:
    """RECORDS of each kind, no numbers twice in one kind; yes and no in
    turn, the units and the place of an answer among the choices given
    in turn."""
    draw = {"round": _round, "calc": _calc, "shop": _shop, "time": _time, "magnitude": _magnitude}
    out = []
    for kind in KINDS:
        given, seen = Counter(), set()
        out += [draw[kind](draws.rng(f"estimate:{kind}:{i}"), i, given, seen)
                for i in range(RECORDS)]
    return tuple(out)


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made()]


# --- the text ---------------------------------------------------------------

def framed(lang: Language, key: str, g: str) -> str:
    """A template, or the one for the gender where it has one."""
    frame = lang.estimate[key]
    return frame if isinstance(frame, str) else frame[g]


def listed(lang: Language, items: list[str], word: str = "and") -> str:
    """«a, b і c»; `word` is the grammar's `and` or `or`; numbers to
    choose from apart by the grammar's `apart` where a comma groups
    their digits ("30,000; 300,000 or 3,000,000")."""
    apart = lang.estimate.get("apart", ", ") if any("," in i for i in items) else ", "
    return realize.listed(items, lang.estimate[word], apart)


def expr(lang: Language, op: str, terms) -> str:
    """«48 · 21», «40 + 10 + 150», «500 − 200»."""
    sign = lang.estimate["times"] if op == "mul" else {"add": "+", "sub": MINUS}[op]
    return f" {sign} ".join(whole(lang, t) for t in terms)


def equation(lang: Language, op: str, terms) -> str:
    """«40 + 10 + 150 = 200»."""
    return f"{expr(lang, op, terms)} = {whole(lang, worked(op, terms))}"


def counted(lang: Language, key: str, n: int, case: str) -> str:
    """«200 гривень», «21 хвилину»: the word in the case and the number's
    plural category; `key` is `money` or `minutes`."""
    return f"{whole(lang, n)} {lang.estimate[key][case][lang.plural(n)]}"


def clock(minute: int, lang: Language | None = None) -> str:
    """A time of day in digits: «9:00», «10:20»; as the language writes
    it (`clock`: {h} the hour, {m} the minutes in two digits): «9 h 40»,
    and a whole hour (`clock_hour`): «9 h»."""
    g = lang.estimate if lang is not None else {}
    # `clock_hour`: a whole hour where it is written otherwise: «9 h»
    frame = g.get("clock_hour", "") if not minute % 60 else ""
    return (frame or g.get("clock", CLOCK)).format(h=minute // 60, m=f"{minute % 60:02d}")


CLOCK = "{h}:{m}"


def at(lang: Language, minute: int) -> str:
    """«о 9:00», «об 11:20», "at 9:00"."""
    frame = lang.estimate["at"]
    if isinstance(frame, dict):
        frame = frame.get(str(minute // 60), frame["default"])
    return frame.format(t=clock(minute, lang))


def unit_said(lang: Language, unit: int) -> str:
    return lang.estimate["units"][UNITS[unit]]


def way(lang: Language, key: str, n: int, of: int) -> str:
    """More or less: a difference (`ways`) or a result far off (`far`)."""
    return lang.estimate[key]["more" if n > of else "less"]


def rounded_terms(r: Record) -> list[int]:
    return [rounded(t, r.unit) for t in r.terms]


def amount(r: Record) -> str:
    """What the numbers of a shop or a trip count."""
    return "money" if r.kind == "shop" else "minutes"


def opening(lang: Language, r: Record) -> list[str]:
    g = lang.estimate
    if r.kind == "round":
        return [lang.fill(g["rule"])] if r.rule else []
    a = person(lang, r.person)
    if r.kind == "shop":
        prices = [whole(lang, t) for t in r.terms[:-1]] + [counted(lang, "money", r.terms[-1], "acc")]
        return [lang.fill(framed(lang, "picked", r.gender).format(a=a, list=listed(lang, prices)))]
    if r.kind == "time":
        legs = ("walk", r.ride, "walk")
        parts = [g["parts"][leg].format(t=counted(lang, "minutes", t, "nom")) for leg, t in zip(legs, r.terms)]
        return [lang.fill(g["trip"].format(a=a, list=listed(lang, parts)))]
    return []


def ask(lang: Language, r: Record, q: Question) -> str:
    g = lang.estimate
    if q.kind == "to":
        return lang.fill(g["to"].format(n=whole(lang, q.n), unit=unit_said(lang, q.unit)))
    if q.kind == "nearer":
        low = q.n - q.n % q.unit
        return lang.fill(g["nearer"].format(n=whole(lang, q.n), a=whole(lang, low),
                                            b=whole(lang, low + q.unit)))
    if q.kind in ("least", "most"):
        return lang.fill(g[q.kind].format(n=whole(lang, q.n), unit=unit_said(lang, q.unit)))
    a = person(lang, r.person)
    if q.kind == "estimate":
        return lang.fill(g["estimate"].format(unit=unit_said(lang, r.unit), expr=expr(lang, r.op, r.terms)))
    if q.kind == "check":
        return lang.fill(framed(lang, "check", r.gender).format(a=a, expr=expr(lang, r.op, r.terms),
                                                                 n=whole(lang, q.n)))
    if q.kind == "exact":
        if r.kind == "calc":
            return lang.fill(g["exact"].format(expr=expr(lang, r.op, r.terms)))
        return lang.fill(g["cost_exact" if r.kind == "shop" else "lasts_exact"])
    if q.kind == "about":
        if r.kind == "shop":
            return lang.fill(g["cost"].format(unit=unit_said(lang, r.unit)))
        return lang.fill(g["lasts"])
    if q.kind == "enough":
        return lang.fill(framed(lang, "enough", r.gender).format(a=a, n=counted(lang, "money", q.n, "nom")))
    if q.kind == "change":
        return lang.fill(framed(lang, "change", r.gender).format(a=a, n=counted(lang, "money", q.n, "acc")))
    if q.kind == "arrive":
        return lang.fill(framed(lang, "arrive", r.gender).format(a=a, at=at(lang, q.n)))
    choices = listed(lang, [whole(lang, o) for o in q.options], "or")
    if q.kind == "nearest":
        return lang.fill(g["nearest"].format(n=whole(lang, q.n), list=choices))
    if q.kind == "product":
        return lang.fill(g["product"].format(expr=expr(lang, "mul", q.terms), list=choices))
    return lang.fill(g["fact"].format(fact=g["facts"][q.fact], list=choices))


def said(lang: Language, r: Record, q: Question, value) -> str:
    g = lang.estimate
    if q.kind == "check":
        sums = equation(lang, r.op, rounded_terms(r))
        if value:
            return lang.fill(g["check_yes"].format(sum=sums, n=whole(lang, q.n)))
        return lang.fill(g["check_no"].format(sum=sums, n=whole(lang, q.n),
                                              way=way(lang, "far", q.n, estimated(r))))
    if isinstance(value, bool):
        return lang.fill(g["enough_yes" if value else "enough_no"].format(
            n=counted(lang, "money", estimated(r), "acc")))
    if q.kind in ("to", "least", "most", "nearest"):
        return whole(lang, value) + "."
    if q.kind == "nearer":
        return lang.fill(g["nearer_answer"].format(n=whole(lang, value)))
    if q.kind == "estimate":
        return equation(lang, r.op, rounded_terms(r)) + "."
    if q.kind == "about":
        return lang.fill(g["about_answer"].format(n=counted(lang, amount(r), value, "acc"),
                                                  sum=equation(lang, "add", rounded_terms(r))))
    if q.kind == "change":
        return lang.fill(g["change_answer"].format(n=counted(lang, "money", value, "acc"),
                                                   sum=equation(lang, "sub", (q.n, estimated(r)))))
    if q.kind == "arrive":
        return lang.fill(g["arrive_answer"].format(at=at(lang, value), t=clock(value, lang)))
    if q.kind == "exact":
        d = abs(value - estimated(r))
        if r.kind == "calc":
            n, d = whole(lang, value), whole(lang, d)
        else:
            n, d = counted(lang, amount(r), value, "acc"), counted(lang, amount(r), d, "acc")
        return lang.fill(capitalized(g["exact_answer"].format(n=n, d=d, way=way(lang, "ways", value, estimated(r)))))
    terms = [leading(t) for t in q.terms] if q.kind == "product" else FACTS[q.fact]
    # «200: 7 × 24 = 168, which is closest to 200» where the language says why
    key = "choice_near" if math.prod(terms) != value and "choice_near" in g else "choice_answer"
    return lang.fill(g[key].format(n=whole(lang, value), sum=equation(lang, "mul", terms)))


def render(lang: Language, r: Record) -> str:
    out = opening(lang, r)
    for q in r.questions:
        out.append(f"> {ask(lang, r, q)}")
        out.append(f"< {said(lang, r, q, answer(r, q))}")
    return "\n".join(out)
