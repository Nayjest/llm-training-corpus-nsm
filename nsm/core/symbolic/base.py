"""What every symbolic kind is made of: the record, the kind, and the
pieces the category modules share — drawing digits, printing a
sequence, reading the canonical data back from a question, and
reducing an expression one operation at a time."""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Callable

LETTERS = "abcdefghijkmnopqrstuvwxyz"   # a to z without l, which looks like 1


@dataclass(frozen=True, slots=True)
class Record:
    kind: str
    seq: tuple = ()          # symbols as written: digits, letters, numbers
    expr: str = ""           # canonical expression, as written
    n: int = 0               # position asked about, from 1
    target: str = ""         # the symbol found, counted or removed
    ins: str = ""            # the digit inserted or put instead
    value: int = 0           # the number asked about
    char: str = ""           # the character whose bytes are asked
    sep: str = " "           # count_up: the separator as written
    k: int = 0               # partition: the divisor
    pos: int = 0             # ring: where the walk starts
    moves: tuple = ()        # ring: each move, signed
    form: str = ""           # a kind in words: words, to_digits or from_digits
    variant: int = 0         # wording variant, the same in every language

    @property
    def draw(self) -> str:
        """Where the record is drawn, so that its place in a release
        stays when the records before it change."""
        return f"symbolic:{self.kind}:{self.variant}"

    @property
    def tags(self) -> frozenset[str]:
        """The arithmetic facts its problem shows («sum:3+4», «mul:6x7»),
        in any form it is told in, so the release keeps the probe's
        facts out of train («Помнож шість на сім» shows «mul:6x7»)."""
        from nsm.core.facts import in_digits
        return frozenset(in_digits(self.expr)) if self.expr else frozenset()


@dataclass(frozen=True)
class Kind:
    """One task: how a problem is drawn, its answer, and how a question
    is read back. `build(rng, i)` gives the record's fields (`i` picks
    the length tier); `answer` is a string, a bool for a yes or no, or
    a tuple of strings, one per answer turn; `read(question)` gives the
    fields again from the question's text alone, or None. `show` prints
    the sequence the way the kind writes it. A kind in words says the
    problems of its `sibling` in words; its `read(question, lang)` reads
    them back in the language's words. A kind whose answer one pass does
    not compute names the kind that writes its steps (`written`, paper
    §3.3): the main model never learns its answer alone, and learns the
    steps."""
    name: str
    category: str
    level: str
    intent: str
    build: Callable[[random.Random, int], dict]
    answer: Callable[[Record], object]
    read: Callable[[str], dict | None]
    show: Callable[[Record], str] = lambda r: spaced(r.seq)
    needs: tuple[str, ...] = ()
    steps: bool = False      # the answer shows its steps; the prompt asks for them
    turns: bool = False      # told a move a turn: a question and an answer for each
    sibling: str = ""        # a kind in words: the kind whose problems it says
    written: str = ""        # an answer beyond one pass: the kind that writes its steps


def spaced(items, sep: str = " ") -> str:
    return sep.join(map(str, items))


def digits(rng: random.Random, n: int) -> tuple:
    return tuple(rng.randint(0, 9) for _ in range(n))


def tier(i: int, sizes: tuple) -> int:
    return sizes[i % len(sizes)]


def is_prime(n: int) -> bool:
    return n >= 2 and all(n % p for p in range(2, math.isqrt(n) + 1))


def balanced(expr: str) -> bool:
    depth = 0
    for ch in expr:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def dyck(rng: random.Random, pairs: int) -> str:
    """A random balanced bracket string of `pairs` pairs."""
    seq, depth, opened = [], 0, 0
    while len(seq) < 2 * pairs:
        if depth == 0 or (opened < pairs and rng.random() < 0.5):
            seq.append("(")
            depth += 1
            opened += 1
        else:
            seq.append(")")
            depth -= 1
    return "".join(seq)


# --- reading a question back --------------------------------------------

_RUN = re.compile(r"(?<![\w])\d+(?:(?:,\s+|\s)\d+)+(?![\w])")
_SYMBOLS = re.compile(rf"(?<![\w])[0-9{LETTERS}](?: [0-9{LETTERS}])+(?![\w])")


def seq_in(text: str) -> tuple:
    """The longest run of numbers in a question, apart by spaces or
    commas, as written."""
    best = ()
    for m in _RUN.finditer(text):
        toks = tuple(t for t in re.split(r"[,\s]+", m.group(0).strip(" ,\n")) if t)
        if len(toks) > len(best):
            best = toks
    return best


def numbers_in(text: str) -> tuple:
    """The longest run as integers."""
    return tuple(map(int, seq_in(text)))


def symbols_in(text: str) -> tuple:
    """The longest run of single symbols, digits or letters, apart by
    spaces."""
    runs = [m.group(0).split() for m in _SYMBOLS.finditer(text)]
    return tuple(max(runs, key=len)) if runs else ()


def slot(name: str, text: str, pattern: str = r"\d+") -> str | None:
    """The value a question prints as `name=value`."""
    m = re.search(rf"(?<![\w]){name}=({pattern})", text)
    return m.group(1) if m else None


def number(name: str, text: str) -> int | None:
    found = slot(name, text, r"[+-]?\d+")
    return int(found) if found is not None else None


def expr_in(text: str, chars: str = r"0-9()+\-*/^%!") -> str:
    """The longest expression a question prints."""
    cands = [c for c in re.findall(rf"[0-9(][{chars}]*", text)
             if any(ch.isdigit() for ch in c)]
    return max(cands, key=len) if cands else ""


# --- written steps ------------------------------------------------------------
# The trace formats of `experiments/catalogue/traces.py`, so that the
# corpus writes the steps the catalogue experiments measure: every line a
# fact a model learns alone (a one-digit product, a sum, a long-division
# step), lines apart by " ; ", the last line the answer.

def mul_lines(a: int, b: int) -> list[str]:
    """a*b one digit of a at a time, from the right, with a running sum:
    9*3=27 ; 2*3=6 ; 27+60=87."""
    lines, acc = [], 0
    for i, d in enumerate(int(c) for c in reversed(str(a))):
        p = d * b
        lines.append(f"{d}*{b}={p}")
        if i:
            lines.append(f"{acc}+{p * 10 ** i}={acc + p * 10 ** i}")
        acc += p * 10 ** i
    return lines


def long_division(a: int, b: int) -> list[str]:
    """a//b as in long division: the leading digits that hold b at least
    once, then the remainder so far, times ten, plus the next digit
    (24//8=3 r0 ; 8//8=1 r0). Every line divides a number below 10*b."""
    digits = str(a)
    k = next((i for i in range(1, len(digits) + 1) if int(digits[:i]) >= b), len(digits))
    q, rest = divmod(int(digits[:k]), b)
    lines = [f"{digits[:k]}//{b}={q} r{rest}"]
    for c in digits[k:]:
        now = rest * 10 + int(c)
        q, rest = divmod(now, b)
        lines.append(f"{now}//{b}={q} r{rest}")
    return lines


def ending(lines: list[str], last: str) -> str:
    """The lines and the answer line, left out when the last line already
    says it (21//5=4 r1)."""
    return " ; ".join(lines + ([] if lines[-1] == last else [last]))


def _binary_op(x: int, op: str, y: int) -> tuple[list[str], int]:
    if op == "*":
        return mul_lines(x, y) + ([f"{x}*{y}={x * y}"] if len(str(x)) > 1 else []), x * y
    value = x + y if op == "+" else x - y
    return [f"{x}{op}{y}={value}"], value


def expr_lines(expr: str) -> tuple[list[str], int]:
    """The lines of an expression worked out, and its value: innermost
    brackets first, then products, then sums and differences from the
    left; each product one digit at a time."""
    lines, num = [], r"\d+"
    while True:
        inner = re.search(rf"\(({num})([+\-*])({num})\)", expr)
        if inner:
            got, value = _binary_op(int(inner[1]), inner[2], int(inner[3]))
            lines += got
            expr = expr[:inner.start()] + str(value) + expr[inner.end():]
            continue
        prod = re.search(rf"(?<![\d)])({num})\*({num})", expr)
        if prod:
            got, value = _binary_op(int(prod[1]), "*", int(prod[2]))
            lines += got
            expr = expr[:prod.start()] + str(value) + expr[prod.end():]
            continue
        flat = re.fullmatch(rf"({num})([+\-])({num})(.*)", expr)
        if not flat:
            return lines, int(expr)
        got, value = _binary_op(int(flat[1]), flat[2], int(flat[3]))
        lines += got
        expr = str(value) + flat[4]


def expr_trace(expr: str) -> str:
    """4*7+3 → 4*7=28 ; 28+3=31 ; 4*7+3=31."""
    lines, value = expr_lines(expr)
    return " ; ".join(lines + [f"{expr}={value}"])


def value_of(expr: str) -> int:
    return expr_lines(expr)[1]
