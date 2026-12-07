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

A number past ten is said from the grammar's `words`: «двадцять» and
«три», "twenty-three", «treinta y uno», an exception where a language
has one («veintitrés»). No answer is zero or above a hundred. Things are
counted within ten only: past it the noun's form follows rules of its
own in each language («двадцять дві груші», «dwadzieścia jeden
gruszek»). The stories count things in a scene; here the same numbers
stand alone.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from nsm.core.realize import Language, capitalized
from nsm.core.story import Concept, Entity, Library, Prop

TOP = 10                  # the largest numeral every language has
BIG = 100                 # the largest number said, from `words` past TOP
BIG_SAMPLE = 150          # sums, differences, comparisons drawn past TOP
THINGS_PER_PAIR = 2       # `add_n`: things drawn for each pair of numbers
OPERATIONS = ("add", "sub", "more", "add_n", "mul", "div", "half", "quarter", "parity", "less")
ONE_NUMBER = frozenset({"half", "quarter", "parity"})     # say {a} only
COUNTED = frozenset({"add_n"})            # things, counted within TOP only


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


def records(lang: Language, library: Library,
            rng: random.Random) -> list[tuple[Sum, str]]:
    """Every sum in every template of its operation, with the sum."""
    return [(s, render(lang, s, template, library)) for s in sums(library, rng)
            for template in templates(lang, s.op, s.past_ten)]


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
    otherwise: «ochenta y seis y diez» would read as two compounds."""
    found = (past_ten and lang.arithmetic.get("past_ten", {}).get(op)) or lang.arithmetic[op]
    return [found] if isinstance(found, str) else found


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
    return f"> {capitalized(question)}\n< {capitalized(answer)}."


def number(lang: Language, n: int) -> str:
    """A number said on its own: «один», «uno» (not «un»), "one"; past
    ten from `words`: a teen, a ten, or a ten and a unit in the
    language's `compound` — «двадцять три», "twenty-three", «treinta y
    uno»; `numbers` says any of them otherwise («veintitrés»)."""
    if own := lang.arithmetic.get("numbers", {}).get(str(n)):
        return own
    if n <= TOP:
        numeral = lang.numerals[str(n)]
        while isinstance(numeral, dict):          # by case, then by gender
            numeral = numeral.get("nom") or numeral["m"]
        return numeral
    words = lang.arithmetic["words"]
    if n < 20:
        return words["teens"][str(n)]
    tens, units = divmod(n, 10)
    if not units:
        return words["tens"][str(n)]
    return words["compound"].format(tens=words["tens"][str(tens * 10)], units=number(lang, units))
