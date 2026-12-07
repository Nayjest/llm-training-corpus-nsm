"""Arithmetic records: numbers on their own, and numbers of things.

    > Два і три — це скільки?          > Скільки буде п'ять мінус два?
    < П'ять.                           < Три.
    > Що більше: три чи п'ять?         > Дві груші й три груші — це скільки груш?
    < П'ять.                           < П'ять груш.

A sum is language-neutral: an operation, two numbers and, for `add_n`,
a thing. The grammar's `arithmetic` section says it; an operation with
several templates is said in each of them, so «і» and «плюс» stand next
to each other on the same numbers. Numbers stay within the numerals
every language has, 1 to 10: no answer is zero or above ten. The stories
count things in a scene; here the same numbers stand alone.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from nsm.core.realize import Language, capitalized
from nsm.core.story import Concept, Entity, Library, Prop

TOP = 10                  # the largest numeral every language has
THINGS_PER_PAIR = 2       # `add_n`: things drawn for each pair of numbers
OPERATIONS = ("add", "sub", "more", "add_n")


@dataclass(frozen=True, slots=True)
class Sum:
    op: str               # one of OPERATIONS
    a: int
    b: int
    thing: str = ""       # an object id, for `add_n`

    @property
    def result(self) -> int:
        if self.op == "sub":
            return self.a - self.b
        if self.op == "more":
            return max(self.a, self.b)
        return self.a + self.b


def sums(library: Library, rng: random.Random) -> list[Sum]:
    """Every sum within 1–10 once; `add_n` with a few things per pair."""
    pairs = [(a, b) for a in range(1, TOP) for b in range(1, TOP) if a + b <= TOP]
    countable = library.objects["countable"]
    return ([Sum("add", a, b) for a, b in pairs]
            + [Sum("sub", a + b, b) for a, b in pairs]
            + [Sum("more", a, b) for a in range(1, TOP + 1)
               for b in range(1, TOP + 1) if a != b]
            + [Sum("add_n", a, b, thing) for a, b in pairs
               for thing in rng.sample(countable, THINGS_PER_PAIR)])


def records(lang: Language, library: Library,
            rng: random.Random) -> list[tuple[Sum, str]]:
    """Every sum in every template of its operation, with the sum."""
    return [(s, render(lang, s, template, library)) for s in sums(library, rng)
            for template in templates(lang, s.op)]


def family(s: Sum) -> str:
    """The fact a sum shows, whichever way it is said: 3 + 4, 4 + 3,
    7 − 4 and 7 − 3 are all «sum:3+4». A comparison shows none."""
    if s.op == "more":
        return ""
    x, y = (s.b, s.result) if s.op == "sub" else (s.a, s.b)
    return f"sum:{min(x, y)}+{max(x, y)}"


def templates(lang: Language, op: str) -> list[str]:
    found = lang.arithmetic[op]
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
        question = lang.fill(template.format(a=number(lang, s.a), b=number(lang, s.b)))
        answer = number(lang, s.result)
    return f"> {capitalized(question)}\n< {capitalized(answer)}."


def number(lang: Language, n: int) -> str:
    """A number said on its own: «один», «uno» (not «un»), "one"."""
    if own := lang.arithmetic.get("numbers", {}).get(str(n)):
        return own
    numeral = lang.numerals[str(n)]
    while isinstance(numeral, dict):          # by case, then by gender
        numeral = numeral.get("nom") or numeral["m"]
    return numeral
