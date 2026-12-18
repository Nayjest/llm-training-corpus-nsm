"""Numbers in words: the problems of the digit kinds, said the way
people say them, so that a skill learned on «7*8» meets «сім помножити
на вісім» in plain text.

    > Скільки буде сім помножити на вісім?
    < П'ятдесят шість.
    > Помнож сім на вісім. Пиши цифрами.
    < 56.
    > Запиши словами добуток 7*8.
    < П'ятдесят шість.
    > Додай тридцять сім і сорок вісім по розрядах: спершу десятки, потім одиниці, тоді разом.
    < Тридцять плюс сорок буде сімдесят; сім плюс вісім буде п'ятнадцять; сімдесят плюс п'ятнадцять буде вісімдесят п'ять.

A kind in words says the problems of its `sibling` (`mul_table_words`
those of `mul_table`), drawn by the sibling's own generator, so a
problem has one canonical key in both and is on one side of a split.
Each record is told in one of three forms (`Record.form`), and the
prompt says which answer it wants (rule 13 of experiments/README.md):

- `words`: asked in words, answered in words;
- `to_digits`: asked in words, a sentence after the question asking
  for digits («Пиши цифрами.»), answered as the sibling answers
  («56», a trace in digits);
- `from_digits`: asked in the sibling's notation («7*8», «37//3»),
  the question asking for words, answered in words.

A question answers in the form its numbers are said in, unless it asks
for the other. The words are language data: the numbers from
`core/number_words.py`, the questions and the answers from the
grammar's `symbolic.words`. Two kinds say their steps in words, the
column addition and subtraction of `add_column` and `sub_column`
spoken: the tens, the units, then both together.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Callable

from nsm.core import number_words
from nsm.core.realize import Language, capitalized
from nsm.core.symbolic import calc, numbers, sequences
from nsm.core.symbolic.base import Kind, Record, value_of

FORMS = ("words", "words", "to_digits", "from_digits")   # drawn: half in words
SIBLINGS = {k.name: k for module in (sequences, calc, numbers) for k in module.KINDS}
SLOT = re.compile(r"\{(\w+)(?::(\w+))?\}")
DIGITS = re.compile(r"\d+")


@dataclass(frozen=True)
class Said:
    """An answer in words: its parts, each an answer template of the
    grammar's `symbolic.words.answers` (or "", the numbers alone, apart
    by `list`) and the numbers it says; parts apart by `steps`."""
    parts: tuple[tuple[str, tuple[int, ...]], ...]


def said(*numbers_: int) -> Said:
    return Said((("", numbers_),))


@dataclass(frozen=True)
class Spec:
    """How a kind in words says its sibling's problems: `numbers` names
    the numbers a question says ({"a": 37, "b": 3}, or a list:
    {"terms": [...]}, {"seq": [...]}); `back` gives the record's fields
    from the numbers read, in order, and the form; `words` the answer in
    words, `digits` in digits (the sibling's answer if None)."""
    sibling: str
    numbers: Callable[[Record], dict]
    back: Callable[[list[int], str], dict | None]
    words: Callable[[Record], object]
    digits: Callable[[Record], str] | None = None
    build: Callable[[random.Random, int], dict] | None = None
    forms: tuple[str, ...] = FORMS


# --- what a question says, and what it gives back -----------------------------

def _pair(op: str) -> tuple[Callable, Callable]:
    """a op b: the two numbers, and the expression back from them."""
    def numbers_(r: Record) -> dict:
        a, b = r.expr.split(op)
        return {"a": int(a), "b": int(b)}

    def back(found: list[int], form: str) -> dict | None:
        return {"expr": f"{found[0]}{op}{found[1]}"} if len(found) == 2 else None
    return numbers_, back


def _terms(r: Record) -> dict:
    return {"terms": [int(x) for x in r.expr.split("+")]}


def _sum_back(found: list[int], form: str) -> dict | None:
    return {"expr": "+".join(map(str, found))} if len(found) >= 2 else None


def _seq(r: Record) -> dict:
    return {"seq": list(r.seq)}


def _seq_back(found: list[int], form: str) -> dict | None:
    return {"seq": tuple(found)} if len(found) >= 2 else None


def _count(r: Record) -> dict:
    return {"a": 1, "b": r.n}


def _count_back(found: list[int], form: str) -> dict | None:
    return {"n": found[1], "sep": ", "} if len(found) == 2 and found[0] == 1 else None


def _digit_number(r: Record) -> dict:
    return {"a": int("".join(map(str, r.seq)))}


def _digit_back(found: list[int], form: str) -> dict | None:
    """A number in words is the number; in digits, its digits apart."""
    if form != "from_digits":
        return {"seq": tuple(int(c) for c in str(found[0]))} if len(found) == 1 else None
    return {"seq": tuple(found)} if len(found) >= 2 and all(d < 10 for d in found) else None


def _digit_build(rng: random.Random, i: int) -> dict:
    """`digit_sum`'s numbers, but none past what is said in words: two
    to six digits."""
    n = rng.randint(10, 10 ** (3, 4, 5, 6)[i % 4] - 1)
    return {"seq": tuple(int(c) for c in str(n))}


def _value(r: Record) -> dict:
    return {"a": r.value}


def _value_back(found: list[int], form: str) -> dict | None:
    return {"value": found[0]} if len(found) == 1 else None


# --- answers -----------------------------------------------------------------

def _column(r: Record, op: str) -> Said:
    """Tens, units, then both together: 37+48 → thirty plus forty is
    seventy; seven plus eight is fifteen; seventy plus fifteen is
    eighty-five. A difference adds its two parts at the end."""
    a, b = (int(x) for x in r.expr.split(op))
    ta, tb, ua, ub = a // 10 * 10, b // 10 * 10, a % 10, b % 10
    name, sign = ("plus", 1) if op == "+" else ("minus", -1)
    tens, units = ta + sign * tb, ua + sign * ub
    return Said(((name, (ta, tb, tens)), (name, (ua, ub, units)), ("plus", (tens, units, tens + units))))


def _remainder(r: Record) -> tuple[int, int]:
    a, b = (int(x) for x in r.expr.split("//"))
    return divmod(a, b)


_SUB, _SUB_BACK = _pair("-")
_MUL, _MUL_BACK = _pair("*")
_DIV, _DIV_BACK = _pair("//")
_MOD, _MOD_BACK = _pair("%")
_ADD, _ADD_BACK = _pair("+")

SPECS = {
    "count_words": Spec("count_up", _count, _count_back,
                        lambda r: said(*range(1, r.n + 1)),
                        lambda r: ", ".join(str(x) for x in range(1, r.n + 1)),
                        build=lambda rng, i: {**SIBLINGS["count_up"].build(rng, i), "sep": ", "}),
    "continue_count_words": Spec("continue_count", _seq, _seq_back,
                                 lambda r: said(r.seq[-1] + 1)),
    "add_small_words": Spec("add_small", _terms, _sum_back, lambda r: said(value_of(r.expr))),
    "add_100_words": Spec("add_100", _terms, _sum_back, lambda r: said(value_of(r.expr))),
    "sub_small_words": Spec("sub_small", _SUB, _SUB_BACK, lambda r: said(value_of(r.expr))),
    "compare_words": Spec("compare_vals", lambda r: {"a": r.seq[0], "b": r.seq[1]},
                          lambda found, form: {"seq": tuple(found)} if len(found) == 2 else None,
                          lambda r: said(max(r.seq))),
    "mul_table_words": Spec("mul_table", _MUL, _MUL_BACK, lambda r: said(value_of(r.expr))),
    "div_rem_words": Spec("div_floor", _DIV, _DIV_BACK,
                          lambda r: Said((("remainder", _remainder(r)),)),
                          lambda r: "{} r{}".format(*_remainder(r))),
    "div_mod_words": Spec("div_mod", _MOD, _MOD_BACK,
                          lambda r: said(_MOD(r)["a"] % _MOD(r)["b"])),
    "mul_tens_words": Spec("mul_tens", _MUL, _MUL_BACK, lambda r: said(value_of(r.expr))),
    "digit_sum_words": Spec("digit_sum", _digit_number, _digit_back, lambda r: said(sum(r.seq)),
                            build=_digit_build),
    "is_prime_words": Spec("is_prime", _value, _value_back,
                           lambda r: SIBLINGS["is_prime"].answer(r), forms=("words",)),
    "add_column_words": Spec("add_column", _ADD, _ADD_BACK, lambda r: _column(r, "+")),
    "sub_column_words": Spec("sub_column", _SUB, _SUB_BACK, lambda r: _column(r, "-")),
    "progressions_words": Spec("progressions_next", _seq, _seq_back,
                               lambda r: said(int(SIBLINGS["progressions_next"].answer(r)))),
}


# --- saying and reading --------------------------------------------------------

def _fill(lang: Language, template: str, r: Record, in_words: bool) -> str:
    """A template with its numbers said in words, each in the case it
    names, or in digits, as the sibling prints them."""
    table, named = lang.symbolic["words"], SPECS[r.kind].numbers(r)
    sibling = SIBLINGS[SPECS[r.kind].sibling]

    def slot(m: re.Match) -> str:
        name, case = m[1], m[2] or "nom"
        if not in_words:
            if name == "expr":
                return r.expr
            if name == "seq":
                return sibling.show(r)
            return str(named[name])
        value = named[name]
        if isinstance(value, list):
            apart = table["terms"] if name == "terms" else table["list"]
            return apart.join(number_words.say(lang, x, case) for x in value)
        return number_words.say(lang, value, case)
    return SLOT.sub(slot, template)


def question(lang: Language, r: Record) -> str:
    """The question in its form: in words, in words asking for digits,
    or in digits asking for words."""
    table = lang.symbolic["words"]
    asks = table["asks"][r.kind]
    if r.form == "from_digits":
        text = _fill(lang, asks["digits"][r.variant % len(asks["digits"])], r, False)
    else:
        templates = asks["words"]
        text = _fill(lang, templates[r.variant % len(templates)], r, True)
        if r.form == "to_digits":
            ask = table["digits"]
            text += " " + ask[r.variant // len(templates) % len(ask)]
    return capitalized(lang.fill(text))


def answer(r: Record):
    """In digits where the question asks for them, in words otherwise."""
    spec = SPECS[r.kind]
    if r.form == "to_digits":
        return (spec.digits or SIBLINGS[spec.sibling].answer)(r)
    return spec.words(r)


def say(lang: Language, s: Said) -> str:
    """An answer in words, without its stop."""
    table = lang.symbolic["words"]
    parts = []
    for name, numbers_ in s.parts:
        words = [number_words.say(lang, n) for n in numbers_]
        parts.append(table["list"].join(words) if not name else
                     table["answers"][name].format(**dict(zip("abc", words))))
    return capitalized(lang.fill(table["steps"].join(parts)))


def read(kind: str, text: str, lang: Language) -> dict | None:
    """The record's fields from its question alone: its numbers in digits
    (asked in digits) or in words, and whether it asks for digits."""
    found = [int(x) for x in DIGITS.findall(text)]
    if found:
        form = "from_digits"
    else:
        found = number_words.read(lang, text)
        asks = lang.symbolic["words"]["digits"]
        form = "to_digits" if any(text.endswith(" " + ask) for ask in asks) else "words"
    if form not in SPECS[kind].forms:
        return None
    fields = SPECS[kind].back(found, form)
    return {**fields, "form": form} if fields else None


def _kind(name: str) -> Kind:
    spec = SPECS[name]
    sibling = SIBLINGS[spec.sibling]
    build = spec.build or sibling.build

    def made(rng: random.Random, i: int) -> dict:
        return {**build(rng, i), "form": rng.choice(spec.forms)}
    return Kind(name, "words", sibling.level, "words", made, answer,
                lambda q, lang: read(name, q, lang), show=sibling.show,
                needs=(spec.sibling,), steps=sibling.steps, sibling=spec.sibling)


KINDS = [_kind(name) for name in SPECS]
