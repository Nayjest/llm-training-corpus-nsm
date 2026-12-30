"""Arithmetic records: numbers on their own, and numbers of things.

    > Два і три — це скільки?          > Скільки буде п'ять мінус два?
    < П'ять.                           < Три.
    > Що більше: три чи п'ять?         > Дві груші й три груші — це скільки груш?
    < П'ять.                           < П'ять груш.

A sum is language-neutral: an operation, two numbers and, for `add_n`,
a thing. The grammar's `arithmetic` section says it; an operation with
several templates is said in each of them, so «і» and «плюс» stand next
to each other on the same numbers. Every sum within 1–10 is said; past
ten, to a hundred, a sample of sums and comparisons, the whole times
table and its divisions, halves, quarters, and even or odd:

    > Скільки буде п'ятдесят два плюс двадцять три?    > Половина числа шістнадцять — це скільки?
    < Сімдесят п'ять.                                  < Вісім.
    > Скільки буде шість помножити на сім?              > Сім — парне чи непарне число?
    < Сорок два.                                       < Непарне.

The same operations are written in digits too, as people type them,
and answered in digits (`written`): each once, a product of the times
table six times and a division three times, each time worded
otherwise; then a drill of two-digit sums and differences (`drill`).
A sum or difference with a number past nine is answered with its
short steps first (`chain`), and then what they give:

    > 17 + 25                     > Скільки буде 56 : 8?
    < 7 + 5 = 12, 10 + 20 = 30, 30 + 12 = 42. Отже, 42.
                                  < 7.
    > 42 - 17 =                   > 6·7=
    < 42 - 10 = 32, 32 - 7 = 25. Отже, 25.
                                  < 42.

The signs are the language's own (`arithmetic.digits.signs`), spaced or
not, and a word for times («7 на 8», "7 times 8"), always spaced.

As people type them, too (`typed`): lower case, with no final mark, and
never capitalized — «1+1=?», «скільки буде 17 + 25», «скільки 7 на 8» in
digits, «два плюс два», «скільки буде сім на вісім» in words, each sum
in each of them beside the operation's own wordings. A sum or
difference with a number past nine typed in words is answered with the
same short steps, in words (`steps`), and then what they give:

    > сорок вісім плюс тридцять один
    < Вісім плюс один — дев'ять, сорок плюс тридцять — сімдесят, сімдесят
      плюс дев'ять — сімдесят дев'ять. Отже, сімдесят дев'ять.

And two operations in one expression (`mixed`): «2+2*2», «(2+3)·4»,
«10 - 2*3», each answered with its two steps, the product or the
brackets first, and then the number:

    > 2+2*2
    < 2 * 2 = 4, 2 + 4 = 6. Отже, 6.

A number past ten is said from the grammar's `words`: «двадцять» and
«три», "twenty-three", «treinta y uno», an exception where a language
has one («veintitrés»). No answer in words is zero or above a hundred;
a sum in digits stops below two hundred. Things are
counted within ten only: past it the noun's form follows rules of its
own in each language («двадцять дві груші», «dwadzieścia jeden
gruszek»). The stories count things in a scene; here the same numbers
stand alone.
"""

from __future__ import annotations

import random
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice

from nsm.core import number_words
from nsm.core.realize import Language, capitalized
from nsm.core.story import Concept, Entity, Library, Prop

TOP = 10                  # the largest numeral every language has
BIG = 100                 # the largest number said, from `words` past TOP
BIG_SAMPLE = 150          # sums, differences, comparisons drawn past TOP
THINGS_PER_PAIR = 2       # `add_n`: things drawn for each pair of numbers
OPERATIONS = ("add", "sub", "more", "add_n", "mul", "div", "half", "quarter", "parity", "less")
ONE_NUMBER = frozenset({"half", "quarter", "parity"})     # say {a} only
COUNTED = frozenset({"add_n"})            # things, counted within TOP only
DIGITS = ("add", "sub", "more", "less", "mul", "div", "half", "quarter", "parity")
SIGNED = frozenset({"add", "sub", "mul", "div"})     # written with a sign: «17 + 25»
ASKS = 10                 # the wordings of `digits.ask` and `typed`; a sum seen again is asked in another
TABLE_SEEN = 6            # times each product of the times table is written in digits
DIVIDED_SEEN = 3          # and each of its divisions
DRILL = 1500              # sums in digits past those said in words, and as many differences
ONE_DIGIT = 0.25          # the share of them with a number of one digit
WRITTEN_TOP = 2 * BIG     # a sum in digits stops below it
HOLE = "\u2060"           # where the expression goes once the wording is filled


@dataclass(frozen=True, slots=True)
class Sum:
    op: str               # one of OPERATIONS
    a: int
    b: int
    thing: str = ""       # an object id, for `add_n`

    @property
    def past_ten(self) -> bool:
        """A number in it, asked or answered, is past ten."""
        return max(self.a, self.b, self.result) > TOP

    @property
    def result(self) -> int:
        """The answer; for `parity`, the remainder: 0 even, 1 odd."""
        return {"sub": lambda: self.a - self.b, "more": lambda: max(self.a, self.b),
                "less": lambda: min(self.a, self.b),
                "mul": lambda: self.a * self.b, "div": lambda: self.a // self.b,
                "half": lambda: self.a // 2, "quarter": lambda: self.a // 4,
                "parity": lambda: self.a % 2}.get(self.op, lambda: self.a + self.b)()


@dataclass(frozen=True, slots=True)
class Written:
    """A sum written in digits, and how: which wording asks it, which
    sign it is written with and whether spaced, and which of two ways
    its steps go, where it has two."""

    sum: Sum
    ask: int = 0
    sign: int = 0
    spaced: bool = True
    way: int = 0


def chain(s: Sum, way: int = 0) -> list[tuple[int, str, int, int]]:
    """The short steps of a sum or difference with a number past nine,
    each (x, op, y, z): x op y is z, and the last z is the answer.

    By columns (`way` 1, both numbers of two digits, units and tens
    apart and then together): 7 + 5 = 12, 10 + 20 = 30, 30 + 12 = 42.
    On (the tens of the second number, then its units): 17 + 20 = 37,
    37 + 5 = 42; 42 − 10 = 32, 32 − 7 = 25. Through the ten, when one
    digit is added past it or taken below it: 38 + 2 = 40, 40 + 5 = 45;
    42 − 2 = 40, 40 − 5 = 35. A sum with fewer than two steps has none:
    40 + 7, 12 + 3."""
    a, b = s.a, s.b
    if s.op not in ("add", "sub") or max(a, b) < TOP:
        return []
    tens, units = b // 10 * 10, b % 10
    if s.op == "add":
        if way % 2 and min(a, b) >= TOP and a % 10 and units:
            u, t = a % 10 + units, a // 10 * 10 + tens
            return [(a % 10, "add", units, u), (a // 10 * 10, "add", tens, t), (t, "add", u, t + u)]
        if tens and units:
            return [(a, "add", tens, a + tens), (a + tens, "add", units, a + b)]
        if not tens and a % 10 + b > 10:
            up = 10 - a % 10
            return [(a, "add", up, a + up), (a + up, "add", b - up, a + b)]
        return []
    if way % 2 and b >= TOP and a % 10 > units > 0 and a // 10 > b // 10:
        u, t = a % 10 - units, a // 10 * 10 - tens
        return [(a % 10, "sub", units, u), (a // 10 * 10, "sub", tens, t), (t, "add", u, t + u)]
    if tens and units:
        return [(a, "sub", tens, a - tens), (a - tens, "sub", units, a - b)]
    if not tens and a >= TOP and 0 < a % 10 < b:
        down = a % 10
        return [(a, "sub", down, a - down), (a - down, "sub", b - down, a - b)]
    return []


def written(found: list[Sum]) -> list[Written]:
    """Each sum but counted things in digits: once, a product of the
    times table `TABLE_SEEN` times and a division `DIVIDED_SEEN` times,
    each time in another wording; then the drill (`drill`), once each.
    How a sum is written is drawn by the sum itself, so it does not move
    the draws of the rest."""
    out = []
    taken = {(s.op, s.a, s.b) for s in found}
    for s in [s for s in found if s.op in DIGITS] + [s for s in drill() if (s.op, s.a, s.b) not in taken]:
        rng = random.Random(f"digits:{s.op}:{s.a}:{s.b}")
        seen = {"mul": TABLE_SEEN, "div": DIVIDED_SEEN}.get(s.op, 1)
        for ask in rng.sample(range(ASKS), seen):
            out.append(Written(s, ask, rng.randrange(12), rng.random() < 0.5, rng.randrange(2)))
    return out


def drill() -> list[Sum]:
    """Sums and differences in digits past those said in words: every
    two one-digit numbers and what one of them leaves of their sum, then
    `DRILL` sums and as many differences with a number of two digits,
    past ten carried or not, a ten borrowed or not; a share `ONE_DIGIT`
    of them with a number of one digit. A sum stops below
    `WRITTEN_TOP`, a difference takes from a number below a hundred."""
    rng = random.Random("digits:drill")
    small = [(a, b) for a in range(1, TOP) for b in range(1, TOP)]
    added = [(a, b) for a in range(1, BIG) for b in range(1, BIG) if max(a, b) >= TOP]
    taken = [(a, b) for a in range(TOP, BIG) for b in range(1, a)]
    def mix(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
        one = [p for p in pairs if min(p) < TOP]
        two = [p for p in pairs if min(p) >= TOP]
        n = round(DRILL * ONE_DIGIT)
        return rng.sample(one, n) + rng.sample(two, DRILL - n)
    found = ([Sum("add", a, b) for a, b in small] + [Sum("sub", a + b, b) for a, b in small]
             + [Sum("add", a, b) for a, b in mix(added)] + [Sum("sub", a, b) for a, b in mix(taken)])
    return list(dict.fromkeys(found))          # a difference of two small ones may come twice


def expression(lang: Language, w: Written) -> tuple[str, str]:
    """«17 + 25», «6·7», «56 : 8», «7 на 8», and the space around its
    sign: a colon is always spaced, or it reads as a time, and so is a
    word."""
    signs = lang.arithmetic["digits"]["signs"][w.sum.op]
    sign = signs[w.sign % len(signs)]
    gap = " " if w.spaced or sign == ":" or sign.isalpha() else ""
    return f"{w.sum.a}{gap}{sign}{gap}{w.sum.b}", gap


def asks(lang: Language) -> list[str]:
    """Every way a sum in digits is asked: the language's own wordings,
    then as people type them (`typed`)."""
    g = lang.arithmetic["digits"]
    return _list(g["ask"]) + _list(g.get("typed", []))


def typed(lang: Language, frame: str, op: str = "") -> bool:
    """Whether a wording is said as people type it, lower case and never
    capitalized: one of `digits.typed`, or of `typed` for an operation."""
    found = lang.arithmetic["digits"].get("typed", []) if not op else lang.arithmetic.get("typed", {}).get(op, [])
    return frame in _list(found)


def said_frame(lang: Language, frame: str, expr: str, gap: str) -> str:
    """A question of `asks` with its expression, capitalized unless typed;
    the expression stays as written: typography would take the space
    before «:» away, and «30: 3» is no division."""
    # the euphony alone: a wording has no slots to fill, and its space
    # before «?» stays where the language writes one («Combien fait 1+1 ?»)
    question = lang._euphonic(frame.format(expr=HOLE, gap=gap)).replace(HOLE, expr)
    return question if typed(lang, frame) else capitalized(question)


def _list(found: str | list[str]) -> list[str]:
    return [found] if isinstance(found, str) else list(found)


# what the steps give, said with no word of any language: «⇒ 42.» It is one
# of the closers of every language (`closers`), so a sum asked in digits
# alone, whose language nothing tells, is closed alike in all of them
NEUTRAL = "⇒ {n}."
NEUTRAL_SHARE = 3         # a question of no letters closes in NEUTRAL one time in this many


def closers(lang: Language) -> list[str]:
    """What a sum's steps close with: the language's `digits.so`
    («Отже, {n}.», «Відповідь: {n}.»), then `NEUTRAL`."""
    so = lang.arithmetic["digits"]["so"]
    return [*([so] if isinstance(so, str) else so), NEUTRAL]


def closer(lang: Language, question: str) -> str:
    """The closer of one sum, drawn by the question itself, apart from
    the wording it is asked in, so no wording keeps one closer. A
    question with no letter at all, «8+4*9», names no language: it
    closes in `NEUTRAL` one time in `NEUTRAL_SHARE`, else as one that has
    words does, in the language's own."""
    so = closers(lang)[:-1]
    key = zlib.crc32(question.encode("utf-8"))
    if not any(c.isalpha() for c in question) and key % NEUTRAL_SHARE == 0:
        return NEUTRAL
    return so[key // NEUTRAL_SHARE % len(so)]


def _variant(found: str | list[str], n: int) -> str:
    return found if isinstance(found, str) else found[n % len(found)]


def said_steps(lang: Language, w: Written) -> str:
    """The steps of a sum as one line, the question's own sign for a
    difference and spaced: «7 + 5 = 12, 10 + 20 = 30, 30 + 12 = 42»."""
    signs = lang.arithmetic["digits"]["signs"]
    sub = signs["sub"][w.sign % len(signs["sub"])]
    sign = {"add": signs["add"][0], "sub": sub}
    return ", ".join(f"{x} {sign[op]} {y} = {z}" for x, op, y, z in chain(w.sum, w.way))


def render_written(lang: Language, w: Written) -> str:
    """The sum in digits and its answer in digits: its steps first,
    where it has them, and then what they give («Отже, 42.»)."""
    g, s = lang.arithmetic["digits"], w.sum
    if s.op in SIGNED:
        expr, gap = expression(lang, w)
        question = said_frame(lang, _variant(asks(lang), w.ask), expr, gap)
    else:
        question = capitalized(lang.fill(_variant(g[s.op], w.ask).format(a=s.a, b=s.b)))
    answer = (lang.arithmetic["parity_answers"]["odd" if s.result else "even"]
              if s.op == "parity" else str(s.result))
    if chain(s, w.way):
        so = lang.fill(closer(lang, question).format(n=HOLE)).replace(HOLE, answer)
        return f"> {question}\n< {said_steps(lang, w)}. {so}"
    return f"> {question}\n< {capitalized(answer)}."


def sums(library: Library, rng: random.Random) -> list[Sum]:
    """Every sum within 1–10 once; `add_n` with a few things per pair.
    Past ten: a sample of sums, differences and comparisons to a hundred,
    the times table to ten by ten and every division in it, the halves
    and quarters of what they divide, every number even or odd. Which
    is less comes last, within ten and past it: what came before keeps
    its place, and so its draw."""
    pairs = [(a, b) for a in range(1, TOP) for b in range(1, TOP) if a + b <= TOP]
    countable = library.objects["countable"]
    small = ([Sum("add", a, b) for a, b in pairs]
             + [Sum("sub", a + b, b) for a, b in pairs]
             + [Sum("more", a, b) for a in range(1, TOP + 1)
                for b in range(1, TOP + 1) if a != b]
             + [Sum("add_n", a, b, thing) for a, b in pairs
                for thing in rng.sample(countable, THINGS_PER_PAIR)])
    # past ten: at least one number of the three is
    big = [(a, b) for a in range(1, BIG) for b in range(1, BIG)
           if a + b <= BIG and a + b > TOP]
    apart = [(a, b) for a in range(1, BIG + 1) for b in range(1, BIG + 1)
             if a != b and max(a, b) > TOP]
    table = [(a, b) for a in range(1, TOP + 1) for b in range(1, TOP + 1)]
    return (small
            + [Sum("add", a, b) for a, b in rng.sample(big, BIG_SAMPLE)]
            + [Sum("sub", a + b, b) for a, b in rng.sample(big, BIG_SAMPLE)]
            + [Sum("more", a, b) for a, b in rng.sample(apart, BIG_SAMPLE)]
            + [Sum("mul", a, b) for a, b in table]
            + [Sum("div", a * b, b) for a, b in table]
            + [Sum("half", 2 * n, 0) for n in range(1, BIG // 2 + 1)]
            + [Sum("quarter", 4 * n, 0) for n in range(1, BIG // 4 + 1)]
            + [Sum("parity", n, 0) for n in range(1, BIG + 1)]
            + [Sum("less", a, b) for a in range(1, TOP + 1)
               for b in range(1, TOP + 1) if a != b]
            + [Sum("less", a, b) for a, b in rng.sample(apart, BIG_SAMPLE)])


@dataclass(frozen=True, slots=True)
class Mixed:
    """Two operations in one expression: `shape` places the numbers,
    a sum or difference and a product, «{a}+{b}*{c}», «({a}+{b})*{c}»."""

    shape: str
    a: int
    b: int
    c: int
    ask: int = 0
    signs: tuple[int, int] = (0, 0)
    spaced: bool = True
    op: str = "mixed"
    thing: str = ""

    @property
    def result(self) -> int:
        a, b, c = self.a, self.b, self.c
        return {"a+b*c": a + b * c, "a*b+c": a * b + c, "a-b*c": a - b * c, "a*b-c": a * b - c,
                "(a+b)*c": (a + b) * c, "a*(b+c)": a * (b + c)}[self.shape]

    @property
    def past_ten(self) -> bool:
        return True


MIXED_SHAPES = ("a+b*c", "a*b+c", "a-b*c", "a*b-c", "(a+b)*c", "a*(b+c)")
MIXED = 70                # expressions of each shape


def mixed() -> list[Mixed]:
    """`MIXED` expressions of each shape, of numbers 1–9 (a difference
    from up to 50), answered with a number from 1 up; drawn on their own."""
    rng = random.Random("digits:mixed")
    found: dict[tuple, Mixed] = {}
    for shape in MIXED_SHAPES:
        while sum(m.shape == shape for m in found.values()) < MIXED:
            a = rng.randint(10, 50) if shape == "a-b*c" else rng.randint(1, 9)
            m = Mixed(shape, a, rng.randint(1, 9), rng.randint(2, 9), rng.randrange(12),
                      (rng.randrange(12), rng.randrange(12)), rng.random() < 0.5)
            if m.result >= 1:
                found.setdefault((shape, m.a, m.b, m.c), m)
    return list(found.values())


def mixed_expression(lang: Language, m: Mixed) -> tuple[str, str]:
    """«2+2*2», «(2 + 3) · 4»: the shape with the language's signs; a word
    for times is no sign here, «2 + 2 на 2» reads as two questions."""
    signs = lang.arithmetic["digits"]["signs"]
    plus, minus = signs["add"][0], signs["sub"][m.signs[0] % len(signs["sub"])]
    times = [x for x in signs["mul"] if not x.isalpha()]
    gap = " " if m.spaced else ""
    sign = {"+": plus, "-": minus, "*": times[m.signs[1] % len(times)]}
    text = "".join(sign[ch].join((gap, gap)) if ch in sign else str(getattr(m, ch)) if ch in "abc" else ch
                   for ch in m.shape)
    return text, gap


def mixed_steps(lang: Language, m: Mixed) -> list[tuple[int, str, int, int]]:
    """The two steps of an expression, the product or the brackets first,
    each (x, sign, y, z) with the expression's own signs."""
    signs = lang.arithmetic["digits"]["signs"]
    times = [x for x in signs["mul"] if not x.isalpha()]
    plus, minus, mul = signs["add"][0], signs["sub"][m.signs[0] % len(signs["sub"])], times[m.signs[1] % len(times)]
    a, b, c = m.a, m.b, m.c
    return {"a+b*c": [(b, mul, c, b * c), (a, plus, b * c, a + b * c)],
            "a*b+c": [(a, mul, b, a * b), (a * b, plus, c, a * b + c)],
            "a-b*c": [(b, mul, c, b * c), (a, minus, b * c, a - b * c)],
            "a*b-c": [(a, mul, b, a * b), (a * b, minus, c, a * b - c)],
            "(a+b)*c": [(a, plus, b, a + b), (a + b, mul, c, (a + b) * c)],
            "a*(b+c)": [(b, plus, c, b + c), (a, mul, b + c, a * (b + c))]}[m.shape]


def render_mixed(lang: Language, m: Mixed) -> str:
    """The expression in one of `asks`, answered with its two steps and
    then the number they give («Отже, 6.»)."""
    expr, gap = mixed_expression(lang, m)
    steps = ", ".join(f"{x} {sign} {y} = {z}" for x, sign, y, z in mixed_steps(lang, m))
    question = said_frame(lang, _variant(asks(lang), m.ask), expr, gap)
    so = lang.fill(closer(lang, question).format(n=HOLE)).replace(HOLE, str(m.result))
    return f"> {question}\n< {steps}. {so}"


Example = tuple[Sum, str] | Written | Mixed


def examples(lang: Language, library: Library, rng: random.Random) -> Iterator[Example]:
    """Every sum in every template of its operation, with the sum; then
    each once more in digits, after them, so the first keep their place;
    then two operations in one expression."""
    found = sums(library, rng)
    for s in found:
        for template in templates(lang, s.op, s.past_ten):
            yield s, template
    yield from written(found)
    yield from mixed()


def told(lang: Language, library: Library, example: Example) -> tuple[Sum | Mixed, str]:
    """Render one example, whether selected by a chat or in a full pass."""
    if isinstance(example, Written):
        return example.sum, render_written(lang, example)
    if isinstance(example, Mixed):
        return example, render_mixed(lang, example)
    s, template = example
    return s, render(lang, s, template, library)


def records(lang: Language, library: Library,
            rng: random.Random, each: int = 0) -> list[tuple[Sum | Mixed, str]]:
    """Render only the requested prefix, or all records for a full pass."""
    rows = examples(lang, library, rng)
    selected = list(rows)[:each] if each < 0 else islice(rows, each or None)
    return [told(lang, library, row) for row in selected]


def family(s: Sum) -> str:
    """The fact a sum shows, whichever way it is said: 3 + 4, 4 + 3,
    7 − 4 and 7 − 3 are all «sum:3+4»; 3 × 4 and 12 ÷ 4 are «mul:3x4».
    A comparison, a half or an even number shows none."""
    if s.op in ("mul", "div"):
        x, y = (s.result, s.b) if s.op == "div" else (s.a, s.b)
        return f"mul:{min(x, y)}x{max(x, y)}"
    if s.op not in ("add", "sub", "add_n"):
        return ""
    x, y = (s.b, s.result) if s.op == "sub" else (s.a, s.b)
    return f"sum:{min(x, y)}+{max(x, y)}"


def templates(lang: Language, op: str, past_ten: bool = False) -> list[str]:
    """How an operation is asked; past ten, `past_ten` may say it
    otherwise: «ochenta y seis y diez» would read as two compounds. Then
    as people type it (`typed`): «два плюс два»."""
    found = (past_ten and lang.arithmetic.get("past_ten", {}).get(op)) or lang.arithmetic[op]
    return _list(found) + _list(lang.arithmetic.get("typed", {}).get(op, []))


def render(lang: Language, s: Sum, template: str, library: Library) -> str:
    """The question and its answer, as two marked lines."""
    if s.op == "add_n":
        thing = Entity("thing", Concept(library.kinds[s.thing]), object=s.thing)
        said = (template.replace("{a}", lang.counted_phrase(thing, "nom", s.a))
                .replace("{b}", lang.counted_phrase(thing, "nom", s.b)))
        question = lang.fill(said, Prop("sum", {"theme": thing}))
        answer = lang.counted_phrase(thing, "nom", s.result)
    else:
        b = "" if s.op in ONE_NUMBER else number(lang, s.b)
        question = lang.fill(template.format(a=number(lang, s.a), b=b))
        answer = (lang.arithmetic["parity_answers"]["odd" if s.result else "even"]
                  if s.op == "parity" else number(lang, s.result))
    if not typed(lang, template, s.op):
        question = capitalized(question)
    elif chain(s, word_way(s)):
        return f"> {question}\n< {said_in_words(lang, s)}"
    return f"> {question}\n< {capitalized(answer)}."


def word_way(s: Sum) -> int:
    """By columns or on, for a sum typed in words: half each, by the sum."""
    return (s.a + s.b) % 2


def said_in_words(lang: Language, s: Sum) -> str:
    """The steps of a sum typed in words, in words, and what they give:
    «Вісім плюс один — дев'ять, …. Отже, сімдесят дев'ять.»"""
    g = lang.arithmetic["steps"]
    steps = ", ".join(g["step"].format(x=number(lang, x), op=g[op], y=number(lang, y), z=number(lang, z))
                      for x, op, y, z in chain(s, word_way(s)))
    so = _variant(closers(lang)[:-1], s.a + s.b)     # a sum said in words says its language
    return f"{capitalized(lang.fill(steps))}. {lang.fill(so.format(n=HOLE)).replace(HOLE, number(lang, s.result))}"


def number(lang: Language, n: int) -> str:
    """A number said on its own: «один», «uno» (not «un»), "one"; past
    ten from `words`: a teen, a ten, or a ten and a unit in the
    language's `compound` — «двадцять три», "twenty-three", «treinta y
    uno»; `numbers` says any of them otherwise («veintitrés»). The
    same words say any number to 999 999 (core/number_words.py)."""
    return number_words.say(lang, n)
