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

import math
import random
import re
from dataclasses import dataclass
from typing import Callable

from nsm.core import number_words
from nsm.core.realize import Language, capitalized
from nsm.core.symbolic import calc, numbers, sequences
from nsm.core.number_words import TOP
from nsm.core.symbolic.base import Kind, Record, is_prime, value_of

FORMS = ("words", "words", "to_digits", "from_digits")   # drawn: half in words
VIA = True       # draw the `via` form too: it carries a problem seen in digits to words (experiments/notation)
SIBLINGS = {k.name: k for module in (sequences, calc, numbers) for k in module.KINDS}
SLOT = re.compile(r"\{(\w+)(?::(\w+))?\}")
DIGITS = re.compile(r"\d+")
OPS = re.compile(r"(?<=\d)([+\-*])(?=\d)")
OP_NAMES = {"+": "plus", "-": "minus", "*": "times"}


@dataclass(frozen=True)
class Said:
    """An answer in words: its parts, each an answer template of the
    grammar's `symbolic.words.answers` (or "", the numbers alone, apart
    by `list`) and the numbers it says; parts apart by `steps`."""
    parts: tuple[tuple[str, tuple[int, ...]], ...]


@dataclass(frozen=True)
class Via:
    """An answer worked in digits first and then said in words: the
    problem and its result as the sibling writes them, the grammar's
    `so`, and the result in words («6*7=42, тобто сорок два»)."""
    digits: str
    said: Said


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
    chain: bool = False      # the question says an expression with its signs: `back` reads them too
    via: bool = True         # its problem is an expression and its result one number: told in `via` too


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


def _chain(r: Record) -> dict:
    """An expression of sums, differences and one product, said with its
    signs in words: «сім помножити на вісім плюс дванадцять»."""
    return {"chain": r.expr}


def _chain_back(found: list[int], form: str, ops: list[str]) -> dict | None:
    if len(found) < 2 or len(ops) != len(found) - 1:
        return None
    return {"expr": "".join(f"{op}{n}" for op, n in zip([""] + ops, found))}


def _chain_steps(expr: str) -> list[tuple[int, str, int, int]]:
    """The steps of an expression a person says: its product first, then
    the sums and differences from the left, each (a, sign, b, result)."""
    terms = re.split(r"([+\-*])", expr)
    numbers_, ops = [int(x) for x in terms[::2]], terms[1::2]
    steps = []
    while "*" in ops:
        at = ops.index("*")
        a, b = numbers_[at], numbers_[at + 1]
        steps.append((a, "*", b, a * b))
        numbers_[at:at + 2], ops[at:at + 1] = [a * b], []
    while ops:
        a, op, b = numbers_[0], ops[0], numbers_[1]
        value = a + b if op == "+" else a - b
        steps.append((a, op, b, value))
        numbers_[:2], ops[:1] = [value], []
    return steps


def _pow(r: Record) -> dict:
    a, b = r.expr.split("^")
    return {"a": int(a), "b": int(b)}


def _pow_back(found: list[int], form: str) -> dict | None:
    return {"expr": f"{found[0]}^{found[1]}"} if len(found) == 2 else None


def _powers_build(rng: random.Random, i: int) -> dict:
    """`powers_small`'s problems that words can say: up to 999,999."""
    while True:
        a, b = rng.randint(2, 10), rng.randint(2, (4, 5, 6, 6)[i % 4])
        if a ** b <= TOP:
            return {"expr": f"{a}^{b}"}


def _precedence_build(rng: random.Random, i: int) -> dict:
    """`precedence_expr`'s shapes with a product of the table, so that
    every step said is one a single pass computes (paper §3.3)."""
    a, b = rng.randint(2, 10), rng.randint(2, 10)
    shape = rng.randrange(3)
    if shape == 2:
        return {"expr": f"{a}*{b}-{rng.randint(2, min(30, a * b))}"}
    c = rng.randint(2, 30)
    return {"expr": f"{a}*{b}+{c}" if shape == 0 else f"{c}+{a}*{b}"}


def _gcd(r: Record) -> dict:
    a, b = r.expr[4:-1].split(",")
    return {"a": int(a), "b": int(b)}


def _gcd_back(found: list[int], form: str) -> dict | None:
    return {"expr": f"gcd({found[0]},{found[1]})"} if len(found) == 2 else None


def _factorial_back(found: list[int], form: str) -> dict | None:
    return {"expr": f"{found[0]}!"} if len(found) == 1 else None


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


def _said_steps(steps: list[tuple[int, str, int, int]]) -> Said:
    return Said(tuple((OP_NAMES[op], (a, b, c)) for a, op, b, c in steps))


def _power_steps(r: Record) -> Said:
    """7^3 → seven times seven is forty-nine; forty-nine times seven is
    three hundred and forty-three."""
    a, b = (int(x) for x in r.expr.split("^"))
    steps, v = [], a
    for _ in range(b - 1):
        steps.append((v, "*", a, v * a))
        v *= a
    return _said_steps(steps)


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
                        build=lambda rng, i: {**SIBLINGS["count_up"].build(rng, i), "sep": ", "}, via=False),
    "continue_count_words": Spec("continue_count", _seq, _seq_back,
                                 lambda r: said(r.seq[-1] + 1), via=False),
    "add_small_words": Spec("add_small", _terms, _sum_back, lambda r: said(value_of(r.expr))),
    "add_100_words": Spec("add_100", _terms, _sum_back, lambda r: said(value_of(r.expr))),
    "sub_small_words": Spec("sub_small", _SUB, _SUB_BACK, lambda r: said(value_of(r.expr))),
    "compare_words": Spec("compare_vals", lambda r: {"a": r.seq[0], "b": r.seq[1]},
                          lambda found, form: {"seq": tuple(found)} if len(found) == 2 else None,
                          lambda r: said(max(r.seq)), via=False),
    "mul_table_words": Spec("mul_table", _MUL, _MUL_BACK, lambda r: said(value_of(r.expr))),
    "div_rem_words": Spec("div_floor", _DIV, _DIV_BACK,
                          lambda r: Said((("remainder", _remainder(r)),)),
                          lambda r: "{} r{}".format(*_remainder(r))),
    "div_mod_words": Spec("div_mod", _MOD, _MOD_BACK,
                          lambda r: said(_MOD(r)["a"] % _MOD(r)["b"])),
    "mul_tens_words": Spec("mul_tens", _MUL, _MUL_BACK, lambda r: said(value_of(r.expr))),
    "digit_sum_words": Spec("digit_sum", _digit_number, _digit_back, lambda r: said(sum(r.seq)),
                            build=_digit_build, via=False),
    "is_prime_words": Spec("is_prime", _value, _value_back,
                           lambda r: SIBLINGS["is_prime"].answer(r), forms=("words",), via=False),
    "add_column_words": Spec("add_column", _ADD, _ADD_BACK, lambda r: _column(r, "+")),
    "sub_column_words": Spec("sub_column", _SUB, _SUB_BACK, lambda r: _column(r, "-")),
    "progressions_words": Spec("progressions_next", _seq, _seq_back,
                               lambda r: said(int(SIBLINGS["progressions_next"].answer(r))), via=False),
    "add_ones_words": Spec("add_ones", _terms, _sum_back, lambda r: said(value_of(r.expr))),
    "mixed_addsub_words": Spec("mixed_addsub", _chain, _chain_back,
                               lambda r: _said_steps(_chain_steps(r.expr)), chain=True),
    "precedence_expr_words": Spec("precedence_expr", _chain, _chain_back,
                                  lambda r: _said_steps(_chain_steps(r.expr)),
                                  build=_precedence_build, chain=True),
    "powers_small_words": Spec("powers_small", _pow, _pow_back,
                               lambda r: said(_pow(r)["a"] ** _pow(r)["b"]), build=_powers_build),
    "powers_two_words": Spec("powers_two", _pow, _pow_back, lambda r: said(2 ** _pow(r)["b"])),
    "powers_trace_words": Spec("powers_trace", _pow, _pow_back, _power_steps),
    "digit_prod_words": Spec("digit_prod", _digit_number, _digit_back,
                             lambda r: said(math.prod(r.seq)), build=_digit_build, via=False),
    "factorial_val_words": Spec("factorial_val", lambda r: {"a": int(r.expr[:-1])}, _factorial_back,
                                lambda r: said(math.factorial(int(r.expr[:-1]))),
                                build=lambda rng, i: {"expr": f"{rng.randint(2, 9)}!"}),
    "gcd_small_words": Spec("gcd_small", _gcd, _gcd_back, lambda r: said(math.gcd(*_gcd(r).values()))),
    "primes_list_words": Spec("primes_list", _value, _value_back,
                              lambda r: said(*(p for p in range(2, r.value + 1) if is_prime(p))),
                              build=lambda rng, i: {"value": rng.randint(10, (20, 30, 50, 50)[i % 4])},
                              via=False),
}


SPECS = dict(sorted(SPECS.items(), key=lambda kv: SIBLINGS[kv[1].sibling].level))  # by level, stable


# --- saying and reading --------------------------------------------------------

def _fill(lang: Language, template: str, r: Record, in_words: bool) -> str:
    """A template with its numbers said in words, each in the case it
    names, or in digits, as the sibling prints them."""
    table, named = lang.symbolic["words"], SPECS[r.kind].numbers(r)
    sibling = SIBLINGS[SPECS[r.kind].sibling]

    def slot(m: re.Match) -> str:
        name, case = m[1], m[2] or "nom"
        if name == "chain" and in_words:
            return _said_chain(lang, r.expr)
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


def _said_chain(lang: Language, expr: str) -> str:
    """An expression in words, each sign said by the grammar's `ops`
    (`plus`, `minus`, `times`), the number after it in the case
    `op_cases` gives the sign («помножити на вісім»)."""
    table = lang.symbolic["words"]
    terms = re.split(r"([+\-*])", expr)
    out = number_words.say(lang, int(terms[0]))
    for op, n in zip(terms[1::2], terms[2::2]):
        name = OP_NAMES[op]
        out += table["ops"][name] + number_words.say(lang, int(n), table.get("op_cases", {}).get(name, "nom"))
    return out


def _ops(lang: Language, text: str, form: str) -> list[str]:
    """The signs a question says, in order: in digits, or as the words
    of the grammar's `ops`."""
    if form == "from_digits":
        return OPS.findall(text)
    sign = {name: op for op, name in OP_NAMES.items()}
    said_as = {w.strip().lower(): sign[name] for name, w in lang.symbolic["words"]["ops"].items()}
    pattern = r"(?<!\w)(" + "|".join(map(re.escape, sorted(said_as, key=len, reverse=True))) + r")(?!\w)"
    return [said_as[m.lower()] for m in re.findall(pattern, text, flags=re.IGNORECASE)]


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
        if r.form in ("to_digits", "via"):
            ask = table["digits" if r.form == "to_digits" else "via"]
            text += " " + ask[r.variant // len(templates) % len(ask)]
    return capitalized(lang.fill(text))


def _result(s: Said) -> Said:
    """The result alone: a steps answer's last number, any other whole."""
    if len(s.parts) == 1:
        return s
    return said(s.parts[-1][1][-1])


def answer(r: Record):
    """In digits where the question asks for them, in words otherwise;
    `via`, worked in digits and then said in words."""
    spec = SPECS[r.kind]
    sibling = SIBLINGS[spec.sibling]
    if r.form in ("to_digits", "via"):
        digits = (spec.digits or sibling.answer)(r)
        if r.form == "to_digits":
            return digits
        return Via(digits if sibling.steps else f"{r.expr}={digits}", _result(spec.words(r)))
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


def say_via(lang: Language, v: Via) -> str:
    """«6*7=42, тобто сорок два», without its stop."""
    words_ = say(lang, v.said)
    return f"{v.digits}, {lang.symbolic['words']['so']} {words_[0].lower()}{words_[1:]}"


def forms(spec: Spec) -> tuple[str, ...]:
    """The forms a kind can be told in: its own, and `via` where it has one."""
    return spec.forms + (("via",) if spec.via else ())


def read(kind: str, text: str, lang: Language) -> dict | None:
    """The record's fields from its question alone: its numbers in digits
    (asked in digits) or in words, and whether it asks for digits."""
    found = [int(x) for x in DIGITS.findall(text)]
    if found:
        form = "from_digits"
    else:
        found = number_words.read(lang, text)
        table = lang.symbolic["words"]
        if any(text.endswith(" " + ask) for ask in table["via"]):
            form = "via"
        elif any(text.endswith(" " + ask) for ask in table["digits"]):
            form = "to_digits"
        else:
            form = "words"
    spec = SPECS[kind]
    if form not in forms(spec):
        return None
    fields = spec.back(found, form, _ops(lang, text, form)) if spec.chain else spec.back(found, form)
    return {**fields, "form": form} if fields else None


def _kind(name: str) -> Kind:
    spec = SPECS[name]
    sibling = SIBLINGS[spec.sibling]
    build = spec.build or sibling.build

    drawn = forms(spec) if VIA else spec.forms

    def made(rng: random.Random, i: int) -> dict:
        return {**build(rng, i), "form": rng.choice(drawn)}
    return Kind(name, "words", sibling.level, "words", made, answer,
                lambda q, lang: read(name, q, lang), show=sibling.show,
                needs=(spec.sibling,), steps=sibling.steps, sibling=spec.sibling)


KINDS = [_kind(name) for name in SPECS]
