"""Number records: powers, roots, fractions and decimals, the number line.

    Квадрат числа — це число, помножене саме на себе, а куб — помножене на себе двічі: 5² = 5 · 5, 5³ = 5 · 5 · 5.
    > Скільки буде 2⁷?
    < 128.
    > Чому дорівнює куб числа 6?
    < 216.
    > Що більше: 3⁴ чи 4³?
    < 3⁴.

    > Між якими двома сусідніми цілими числами лежить √50?
    < Між 7 і 8.

    > Запиши 0,35 у вигляді нескоротного звичайного дробу.
    < 7/20.

    На числовій прямій позначено точки A і B:
         A                   B
    |---------|---------|---------|---------|
    −2        −1        0         1         2
    > Яке число позначає точка A?
    < −1,5.

    > Катети прямокутного трикутника дорівнюють 2 і 3. Чому дорівнює гіпотенуза?
    < √13.

    У трикутнику ABC кут C прямий, AC = 6, BC = 8, AB = 10.
    > Чому дорівнює sin A?
    < 4/5.

    > Знайди гострий кут x, якщо cos x = √3/2.
    < 30°.

As in the grid records (core/grid.py), no one acts: a record asks three
questions of one kind, and half of the records first say the rule they
follow. Numbers are written as digits, as a school writes them: the
language's decimal mark («0,75», "0.75"), its grouping of thousands
(«1 000 000», "1,000,000"), a minus sign «−», powers with a raised
exponent («2⁷», «10⁶»), roots with «√» and «∛», fractions with a slash
(«7/20»). The kinds:

- `power`: a square, a cube, a power of two, three, five or ten; the
  square or the cube of a number; how many zeros a power of ten has;
  which of two powers is greater.
- `root`: a square root or a cube root that is whole; between which two
  whole numbers one that is not whole lies; which is greater, a root or
  a whole number.
- `fraction`: a fraction as a decimal, a decimal as a fraction in lowest
  terms, a fraction reduced, which is greater, a fraction or a decimal.
- `line`: two or three points on a number line drawn one character a
  tenth, a mark `|` at each whole number with the number below it:
  which number a point marks, which of two marks the greater one, which
  lies closer to zero, how far apart two lie.
- `pythagoras`: the hypotenuse of a right triangle from its legs, a leg
  from the hypotenuse and the other leg, the diagonal of a rectangle,
  whether three sides make a right triangle (yes or no). A side is
  whole, or the square root of a number no square divides («√13»).
- `trig`: a right triangle ABC, the right angle at C, its three sides
  whole; the sine, the cosine or the tangent of A or of B, a fraction
  in lowest terms.
- `angles`: the sine, the cosine or the tangent of 0°, 30°, 45°, 60°,
  90° («√2/2»), which of two such is greater, which acute angle has a
  given one.

Every answer is computed exactly (fractions, whole square roots, the
table of the common angles), a comparison only of two that differ by at
least a hundredth, and `nsm.validate` reads every number back from the
text, the points from the drawing, the sides from the triangle, and
computes them again.

The grammar's `numbers` section says it: `decimal` and `group` write
the numbers, `functions` the names of sine, cosine and tangent («tg»,
"tan", «sen»), `<kind>_rule` says a rule, `line` opens a drawing and
`triangle` a triangle, `value`, `square`, `cube`, `zeros`, `more`,
`between` (answered by `between_answer`), `to_decimal`, `to_fraction`,
`reduce`, `at`, `right`, `nearer`, `distance`, `hypotenuse`, `leg`,
`diagonal`, `is_right`, `ratio`, `table` and `angle` ask.
"""

from __future__ import annotations

import functools
import math
import random
from dataclasses import dataclass
from fractions import Fraction

from nsm.core.realize import Language, listed
from nsm.core import draws

KINDS = ("power", "root", "fraction", "line", "pythagoras", "trig", "angles")
RECORDS = 60              # records of each kind
RULE = 0.5                # how often a record says its rule first
NAMES = "ABC"
UNIT = 10                 # characters of the drawn line per one
MINUS = "−"
RAISED = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
LOWERED = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
TERMINATING = (2, 4, 5, 8, 10, 20, 25)    # denominators with a decimal that ends
FUNCTIONS = ("sin", "cos", "tan")
ACUTE = (30, 45, 60)      # the acute angles whose sine a school knows by heart


@dataclass(frozen=True, slots=True)
class Expr:
    """A number as the text writes it: a whole number `n` (a), a power
    `pow` (a to the b), a root `root` (the b-th root of a), a fraction
    `frac` (a/b), a decimal `dec` (a/b written in digits after a mark),
    a root over a whole number `surd` (√a/b), an angle `deg` (a degrees),
    `sin`, `cos` or `tan` of a degrees."""
    form: str
    a: int
    b: int = 1


@dataclass(frozen=True, slots=True)
class Question:
    kind: str             # value, square, cube, zeros, more, between, to_decimal,
                          # to_fraction, reduce, at, right, nearer, distance,
                          # hypotenuse, leg, diagonal, is_right, ratio, table, angle
    a: Expr | str | None = None   # a number, or a letter: a point on the line, an angle
    b: Expr | str | None = None   # the other one of a comparison or a distance
    c: Expr | None = None         # the third side
    f: str = ""                   # one of FUNCTIONS


@dataclass(frozen=True, slots=True)
class Record:
    kind: str                     # one of KINDS
    rule: bool                    # the record says its rule first
    questions: tuple[Question, ...]
    start: int = 0                # line: the first whole number drawn
    span: int = 0                 # line: how many ones are drawn
    points: tuple[tuple[str, int], ...] = ()   # line: (letter, tenths)
    sides: tuple[int, ...] = ()   # trig: AC, BC, AB


def _triples(top: int) -> tuple[tuple[int, int, int], ...]:
    """The right triangles with whole sides, none longer than top."""
    return tuple((a, b, math.isqrt(a * a + b * b)) for a in range(1, top) for b in range(a + 1, top)
                 if math.isqrt(a * a + b * b) ** 2 == a * a + b * b
                 and math.isqrt(a * a + b * b) <= top)


TOP = 60                  # no side of a right triangle asked of is longer
TRIPLES = _triples(TOP)
PRIMITIVE = tuple(t for t in TRIPLES if math.gcd(*t) == 1)    # 3, 4, 5 … 28, 45, 53
# sine, cosine and tangent of the common angles, exact
TABLE = {("sin", 0): Expr("n", 0), ("sin", 30): Expr("frac", 1, 2), ("sin", 45): Expr("surd", 2, 2),
         ("sin", 60): Expr("surd", 3, 2), ("sin", 90): Expr("n", 1),
         ("tan", 0): Expr("n", 0), ("tan", 30): Expr("surd", 3, 3), ("tan", 45): Expr("n", 1),
         ("tan", 60): Expr("root", 3, 2)}
TABLE |= {("cos", d): TABLE["sin", 90 - d] for d in (0, 30, 45, 60, 90)}
COMMON = tuple(sorted(TABLE))


@functools.cache
def value(e: Expr) -> Fraction | float:
    """Exact, but for a root that is not whole («√3», «√2/2»)."""
    if e.form in ("n", "deg"):
        return Fraction(e.a)
    if e.form in FUNCTIONS:
        return value(TABLE[e.form, e.a])
    if e.form == "surd":
        return math.sqrt(e.a) / e.b
    if e.form == "pow":
        return Fraction(e.a) ** e.b
    if e.form in ("frac", "dec"):
        return Fraction(e.a, e.b)
    whole = round(e.a ** (1 / e.b))           # root
    return Fraction(whole) if whole ** e.b == e.a else e.a ** (1 / e.b)


def whole(lang: Language, n: int) -> str:
    """«1 000 000», "1,000,000", «−3»: grouped as the language groups."""
    g = lang.numbers["group"]
    digits = str(abs(n))
    if abs(n) >= g["from"]:
        head = len(digits) % 3 or 3
        digits = g["mark"].join([digits[:head]] + [digits[i:i + 3]
                                                   for i in range(head, len(digits), 3)])
    return (MINUS if n < 0 else "") + digits


def decimal(lang: Language, x: Fraction) -> str:
    """A fraction whose decimal ends, in digits: «0,75», "−1.5"."""
    sign, x = (MINUS if x < 0 else ""), abs(x)
    places = 0
    while (x * 10 ** places).denominator != 1:
        places += 1
    n = int(x * 10 ** places)
    if not places:
        return sign + whole(lang, n)
    head, tail = divmod(n, 10 ** places)
    return f"{sign}{whole(lang, head)}{lang.numbers['decimal']}{tail:0{places}d}"


def written(lang: Language, e: Expr) -> str:
    if e.form == "n":
        return whole(lang, e.a)
    if e.form == "pow":
        return f"{e.a}{str(e.b).translate(RAISED)}"
    if e.form == "root":
        return ("√" if e.b == 2 else "∛") + str(e.a)
    if e.form == "frac":
        return f"{e.a}/{e.b}"
    if e.form == "surd":
        return f"√{e.a}/{e.b}"
    if e.form == "deg":
        return f"{e.a}°"
    if e.form in FUNCTIONS:
        return f"{lang.numbers['functions'][e.form]} {e.a}°"
    return decimal(lang, Fraction(e.a, e.b))


def read(lang: Language, text: str) -> Expr | None:
    """What `written` wrote, read back; None for anything else."""
    g = lang.numbers
    if text.endswith("°"):
        name, _, degrees = text[:-1].rpartition(" ")
        form = ({v: k for k, v in g["functions"].items()} | {"": "deg"}).get(name)
        if form is None or not degrees.isdigit() or (
                form in FUNCTIONS and (form, int(degrees)) not in TABLE):
            return None                   # a function only of the angles the table knows
        return Expr(form, int(degrees))
    if text[:1] == "√" and "/" in text:
        a, _, b = text[1:].partition("/")
        return Expr("surd", int(a), int(b)) if a.isdigit() and b.isdigit() else None
    if text[:1] in "√∛" and text[1:].isdigit():
        return Expr("root", int(text[1:]), 2 if text[0] == "√" else 3)
    if "/" in text:
        a, _, b = text.partition("/")
        return Expr("frac", int(a), int(b)) if a.isdigit() and b.isdigit() else None
    raised = text.lstrip("0123456789")
    if raised and raised.translate(LOWERED).isdigit() and len(raised) < len(text):
        return Expr("pow", int(text[:-len(raised)]), int(raised.translate(LOWERED)))
    sign = -1 if text.startswith(MINUS) else 1
    body = text.removeprefix(MINUS).replace(g["group"]["mark"], "")
    head, mark, tail = body.partition(g["decimal"])
    if not head.isdigit() or mark and not tail.isdigit():
        return None
    if not mark:
        return Expr("n", sign * int(head))
    x = sign * (int(head) + Fraction(int(tail), 10 ** len(tail)))
    return Expr("dec", x.numerator, x.denominator)


def side(square: int) -> Expr | None:
    """The side whose square this is: whole, or the root of a number no
    square divides; None for any other (√8 is 2√2, not asked)."""
    if square <= 0:
        return None
    n = math.isqrt(square)
    if n * n == square:
        return Expr("n", n)
    return Expr("root", square, 2) if all(square % (k * k) for k in range(2, n + 1)) else None


def answer(r: Record, q: Question):
    """What the numbers give: a number (an Expr), a pair of whole numbers
    (between), the greater of two as written, a point's letter, yes or
    no (True, False)."""
    if q.kind in ("hypotenuse", "diagonal", "leg", "is_right") and any(
            e.form != "n" for e in (q.a, q.b, q.c) if e):
        return None                   # sides are whole
    if q.kind in ("hypotenuse", "diagonal"):
        return side(q.a.a ** 2 + q.b.a ** 2)
    if q.kind == "leg":
        return side(q.a.a ** 2 - q.b.a ** 2)
    if q.kind == "is_right":
        x, y, z = sorted(e.a for e in (q.a, q.b, q.c))
        return None if x + y <= z else x * x + y * y == z * z
    if q.kind == "ratio":
        ac, bc, ab = r.sides
        near, far = (ac, bc) if q.a == "A" else (bc, ac)    # the legs at the angle, across it
        x = {"sin": Fraction(far, ab), "cos": Fraction(near, ab), "tan": Fraction(far, near)}[q.f]
        return Expr("n", x.numerator) if x.denominator == 1 else Expr("frac", x.numerator, x.denominator)
    if q.kind == "table":
        return TABLE.get((q.a.form, q.a.a))
    if q.kind == "angle":
        found = [d for d in ACUTE if TABLE[q.f, d] == q.a]
        return Expr("deg", found[0]) if found else None
    if q.kind in ("at", "right", "nearer", "distance"):
        at = {name: Fraction(t, UNIT) for name, t in r.points}
        if q.kind == "at":
            x = at[q.a]
            return Expr("dec", x.numerator, x.denominator)
        a, b = at[q.a], at[q.b]
        if q.kind == "distance":
            return Expr("dec", abs(a - b).numerator, abs(a - b).denominator)
        if q.kind == "right":
            return None if a == b else q.a if a > b else q.b
        return None if abs(a) == abs(b) else q.a if abs(a) < abs(b) else q.b
    if q.kind == "value":
        x = value(q.a)
        return Expr("n", int(x)) if isinstance(x, Fraction) and x.denominator == 1 else None
    if q.kind in ("square", "cube"):
        return Expr("n", q.a.a ** (2 if q.kind == "square" else 3))
    if q.kind == "zeros":
        x = value(q.a)
        n = len(str(int(x))) - 1
        return Expr("n", n) if x == 10 ** n else None
    if q.kind == "more":
        a, b = value(q.a), value(q.b)
        return None if abs(a - b) < Fraction(1, 100) else q.a if a > b else q.b
    if q.kind == "between":
        low = math.isqrt(q.a.a) if q.a.b == 2 else round(q.a.a ** (1 / 3) - 0.5)
        return None if low ** q.a.b == q.a.a else (low, low + 1)
    x = value(q.a)
    if q.kind == "to_decimal":
        return Expr("dec", x.numerator, x.denominator) if 10 ** 6 % x.denominator == 0 else None
    return Expr("frac", x.numerator, x.denominator)      # to_fraction, reduce


# --- what a record asks -------------------------------------------------

def _power_pools() -> tuple[list[Expr], list[tuple[Expr, Expr]]]:
    """The powers a record chooses from, and the near pairs it compares."""
    pows = ([Expr("pow", a, 2) for a in range(2, 26)] + [Expr("pow", a, 3) for a in range(2, 11)]
            + [Expr("pow", 2, k) for k in range(4, 11)] + [Expr("pow", 3, k) for k in range(3, 7)]
            + [Expr("pow", 5, k) for k in (3, 4)] + [Expr("pow", 10, k) for k in range(2, 7)])
    valued = [(p, value(p)) for p in pows]
    # two near one another, neither past 1,100: 2⁵ and 5², 2¹⁰ and 10³
    pairs = [(a, b) for a, va in valued for b, vb in valued
             if a.a != b.a and a.b != b.b and a != b and max(va, vb) <= 1100
             and va != vb and max(va, vb) <= 3 * min(va, vb)]
    return pows, pairs


POWS, PAIRS = _power_pools()


def _power(rng: random.Random) -> list[Question]:
    asked = {
        "value": lambda: Question("value", rng.choice(POWS)),
        "square": lambda: Question("square", Expr("n", rng.randint(11, 30))),
        "cube": lambda: Question("cube", Expr("n", rng.randint(2, 10))),
        "zeros": lambda: Question("zeros", Expr("pow", 10, rng.randint(2, 9))),
        "more": lambda: Question("more", *rng.choice(PAIRS)),
    }
    return [asked[k]() for k in rng.sample(sorted(asked), 3)]


def _root(rng: random.Random) -> list[Question]:
    def plain():
        return Expr("root", rng.randint(2, 20) ** 2, 2)
    def cubic():
        return Expr("root", rng.randint(2, 10) ** 3, 3)
    def between():
        while True:
            n = rng.randint(2, 400)
            if math.isqrt(n) ** 2 != n:
                return Question("between", Expr("root", n, 2))
    def more():
        while True:
            n = rng.randint(5, 400)
            k = math.isqrt(n) + rng.choice((0, 1))
            if k * k != n and abs(math.sqrt(n) - k) >= 0.01:
                pair = [Expr("root", n, 2), Expr("n", k)]
                rng.shuffle(pair)
                return Question("more", *pair)
    asked = {"value": lambda: Question("value", plain()),
             "cubic": lambda: Question("value", cubic()),
             "between": between, "more": more}
    return [asked[k]() for k in rng.sample(sorted(asked), 3)]


def _fraction(rng: random.Random) -> list[Question]:
    def lowest(bottoms=TERMINATING) -> tuple[int, int]:
        while True:
            b = rng.choice(bottoms)
            a = rng.randint(1, b - 1)
            if math.gcd(a, b) == 1:
                return a, b
    def to_decimal():
        return Question("to_decimal", Expr("frac", *lowest()))
    def to_fraction():
        a, b = lowest()
        return Question("to_fraction", Expr("dec", a, b))
    def reduce():
        a, b = lowest(tuple(range(3, 13)))
        k = rng.randint(2, 6)
        return Question("reduce", Expr("frac", a * k, b * k))
    def more():
        while True:
            a, b = lowest(tuple(range(3, 13)))
            d = Fraction(rng.randint(1, 99), 100)
            if abs(Fraction(a, b) - d) >= Fraction(1, 100):
                pair = [Expr("frac", a, b), Expr("dec", d.numerator, d.denominator)]
                rng.shuffle(pair)
                return Question("more", *pair)
    asked = {"to_decimal": to_decimal, "to_fraction": to_fraction, "reduce": reduce, "more": more}
    return [asked[k]() for k in rng.sample(sorted(asked), 3)]


def _line(rng: random.Random) -> Record:
    """Two or three points on a line from `start` over `span` ones, three
    tenths apart at least; which number a point marks, then two of the
    other questions, of two points that differ the way asked."""
    start, span = rng.randint(-5, 1), rng.randint(3, 5)
    places = list(range(start * UNIT, (start + span) * UNIT + 1))
    while True:
        tenths = sorted(rng.sample(places, rng.choice((2, 3))))
        if all(b - a >= 3 for a, b in zip(tenths, tenths[1:])):
            break
    rng.shuffle(tenths)
    points = tuple(zip(NAMES, tenths))
    r = Record("line", False, (), start, span, tuple(sorted(points, key=lambda p: p[1])))
    pairs = [(a, b) for a, _ in points for b, _ in points if a < b]
    asked = [Question("at", rng.choice(points)[0])]
    for kind in rng.sample(("right", "nearer", "distance"), 2):
        fit = [Question(kind, *ab) for a, b in pairs for ab in ((a, b), (b, a))
               if answer(r, Question(kind, a, b)) is not None]
        if fit:
            asked.append(rng.choice(fit))
    return Record("line", rng.random() < RULE, tuple(asked), start, span, r.points)


def _triple(rng: random.Random) -> list[int]:
    """A right triangle with whole sides: one of the primitive ones, then
    a multiple of it, so 3, 4, 5 is not half of them."""
    sides = rng.choice(PRIMITIVE)
    k = rng.randint(1, TOP // sides[2])
    return [k * s for s in sides]


def _pythagoras(rng: random.Random) -> list[Question]:
    """Half of the sides from a right triangle with whole sides, half
    with a side that is the root of a number no square divides; three
    sides that make a right triangle or, one of them one off, do not."""
    def n(x):
        return Expr("n", x)
    def legs() -> list[Expr]:
        if rng.random() < 0.5:
            pair = _triple(rng)[:2]
        else:
            while True:
                pair = rng.sample(range(1, 13), 2)
                if getattr(side(pair[0] ** 2 + pair[1] ** 2), "form", "") == "root":
                    break
        rng.shuffle(pair)
        return [n(x) for x in pair]
    def leg():
        if rng.random() < 0.5:
            a, b, c = _triple(rng)
            return Question("leg", n(c), n(rng.choice((a, b))))
        while True:
            c = rng.randint(3, 15)
            b = rng.randint(1, c - 1)
            if getattr(side(c * c - b * b), "form", "") == "root":
                return Question("leg", n(c), n(b))
    def is_right():
        sides = _triple(rng)
        if rng.random() < 0.5:
            while True:
                near = sides[:]
                near[rng.randrange(3)] += rng.choice((-1, 1))
                x, y, z = sorted(near)
                if x + y > z and x * x + y * y != z * z:
                    sides = near
                    break
        rng.shuffle(sides)
        return Question("is_right", *map(n, sides))
    asked = {"hypotenuse": lambda: Question("hypotenuse", *legs()),
             "diagonal": lambda: Question("diagonal", *legs()),
             "leg": leg, "is_right": is_right}
    return [asked[k]() for k in rng.sample(sorted(asked), 3)]


def _trig(rng: random.Random) -> Record:
    """A right triangle with whole sides, the right angle at C; three of
    the sine, the cosine and the tangent of A and of B."""
    ac, bc, ab = _triple(rng)
    if rng.random() < 0.5:
        ac, bc = bc, ac
    asked = rng.sample([Question("ratio", p, f=f) for p in "AB" for f in FUNCTIONS], 3)
    return Record("trig", rng.random() < RULE, tuple(asked), sides=(ac, bc, ab))


def _angles(rng: random.Random) -> list[Question]:
    """The value of a function at a common angle, which of two such
    values is greater, which acute angle a function's value belongs to."""
    def table():
        return Question("table", Expr(*rng.choice(COMMON)))
    def more():
        while True:
            a, b = (Expr(*x) for x in rng.sample(COMMON, 2))
            if abs(value(a) - value(b)) >= 0.01:
                return Question("more", a, b)
    def angle():
        f = rng.choice(FUNCTIONS)
        return Question("angle", TABLE[f, rng.choice(ACUTE)], f=f)
    asked = {"table": table, "more": more, "angle": angle}
    return [asked[k]() for k in rng.sample(("table", "table", "more", "angle"), 3)]


@functools.cache
def _made() -> tuple[Record, ...]:
    out = []
    for kind in KINDS:
        for i in range(RECORDS):
            rng = draws.rng(f"numbers:{kind}:{i}")
            if kind in ("line", "trig"):
                out.append({"line": _line, "trig": _trig}[kind](rng))
                continue
            draw = {"power": _power, "root": _root, "fraction": _fraction,
                    "pythagoras": _pythagoras, "angles": _angles}[kind]
            asked = draw(rng)
            while len({value(e) for e in _numbers(asked)}) < len(_numbers(asked)):
                asked = draw(rng)
            out.append(Record(kind, rng.random() < RULE, tuple(asked)))
    return tuple(dict.fromkeys(out))


def made() -> list[Record]:
    """RECORDS of each kind; no record twice, no number twice in one."""
    return list(_made())


def _numbers(asked: list[Question]) -> list[Expr]:
    return [e for q in asked for e in (q.a, q.b, q.c) if e]


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made()]


# --- the text -------------------------------------------------------------

def drawing(r: Record) -> list[str]:
    """The points' letters above the line, the line with a mark at each
    whole number, the numbers below their marks."""
    width = r.span * UNIT + 1
    top = [" "] * width
    for name, t in r.points:
        top[t - r.start * UNIT] = name
    line = "".join("|" if i % UNIT == 0 else "-" for i in range(width))
    below = [" "] * (width + 3)
    for k in range(r.span + 1):
        label = f"{MINUS if r.start + k < 0 else ''}{abs(r.start + k)}"
        below[k * UNIT:k * UNIT + len(label)] = label
    return ["".join(top).rstrip(), line, "".join(below).rstrip()]


def ask(lang: Language, q: Question) -> str:
    g = lang.numbers
    slots = {k: e if isinstance(e, str) else written(lang, e) if e else ""
             for k, e in (("a", q.a), ("b", q.b), ("c", q.c))}
    return g[q.kind].format(p=slots["a"], f=g["functions"].get(q.f, ""), **slots)


def said(lang: Language, q: Question, value) -> str:
    if isinstance(value, bool):
        return lang.answers["yes" if value else "no"]
    if q.kind == "between":
        return lang.numbers["between_answer"].format(a=value[0], b=value[1]) + "."
    if isinstance(value, str):
        return f"{value}."
    return written(lang, value) + "."


def opening(lang: Language, r: Record) -> list[str]:
    """The rule, if the record says it; a line's points and drawing, a
    triangle's sides. The drawing is no sentence: no euphony touches it."""
    g = lang.numbers
    out = [lang.fill(g[f"{r.kind}_rule"])] if r.rule else []
    if r.kind == "line":
        out.append(lang.fill(g["line"].format(list=listed([n for n, _ in sorted(r.points)], lang.numbers["and"]))))
        out += drawing(r)
    if r.kind == "trig":
        out.append(lang.fill(g["triangle"].format(**dict(zip("abc", (whole(lang, s)
                                                                  for s in r.sides))))))
    return out


def render(lang: Language, r: Record) -> str:
    out = opening(lang, r)
    for q in r.questions:
        out.append(f"> {lang.fill(ask(lang, q))}")
        out.append(f"< {said(lang, q, answer(r, q))}")
    return "\n".join(out)
