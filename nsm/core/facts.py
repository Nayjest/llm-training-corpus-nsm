"""The arithmetic facts a text shows, named as `arithmetic.family` names
them: «3+4», «4 + 3 = 7», «7 - 4», «7 − 3 = 4» all show «sum:3+4»; «6*7»,
«6 × 7», «42//6», «42 ÷ 6» show «mul:6x7».

The release keeps the facts the probe holds out (`release.PROBE`) out of
train. A record shows such a fact when it asks it, and also when one
of its steps says it: the ring's «4+3=7», a column's units, an
arithmetic answer's «7 - 4 = 3». So the split reads every binary
expression a text writes in digits (`in_digits`), and one it says with
the grammar's signs in words, «сім мінус чотири» (`in_words`).
"""

from __future__ import annotations

import re
from functools import cache

from nsm.core import number_words
from nsm.core.realize import Language

# a binary expression in digits; overlapping, so a chain «5+3+4» shows 5+3 and 3+4
DIGITS = re.compile(r"(?=(?<![\d.,])(\d+)\s*(\+|-|−|×|\*|·|÷|//|/)\s*(\d+)(?![\d.,]\d))")
SIGNS = {"plus": "+", "minus": "-", "times": "*"}
BREAK = re.compile(r"[.,;:!?—–\n«»„“\"()]")


def fact(a: int, op: str, b: int) -> str:
    """The family of a op b, or "" when it is none: a difference names
    the sum it undoes, a quotient the product, and only when exact."""
    if op == "+":
        kind, x, y = "sum", a, b
    elif op in "-−":
        kind, x, y = "sum", b, a - b
    elif op in "×*·":
        kind, x, y = "mul", a, b
    else:
        if b == 0 or a % b:
            return ""
        kind, x, y = "mul", b, a // b
    if x < 0 or y < 0:
        return ""
    x, y = min(x, y), max(x, y)
    return f"sum:{x}+{y}" if kind == "sum" else f"mul:{x}x{y}"


def in_digits(text: str) -> set[str]:
    """The facts of every expression the text writes in digits."""
    return {f for a, op, b in DIGITS.findall(text) if (f := fact(int(a), op, int(b)))}


@cache
def _signs(code: str) -> tuple[re.Pattern, dict[str, str]] | None:
    ops = Language.load(code).symbolic.get("words", {}).get("ops")
    if not ops:
        return None
    said = {word.strip().lower(): SIGNS[name] for name, word in ops.items() if name in SIGNS}
    words = "|".join(map(re.escape, sorted(said, key=len, reverse=True)))
    return re.compile(rf"(?<![\w'’])({words})(?![\w'’])", re.IGNORECASE), said


def in_words(lang: Language, text: str) -> set[str]:
    """The facts the text says with the grammar's signs (`symbolic.words.ops`)
    between two numbers in words: the number just before the sign and the
    one just after, within one clause."""
    signs = _signs(lang.code)
    if signs is None:
        return set()
    pattern, said = signs
    parts = pattern.split(text)
    found = set()
    for i in range(1, len(parts) - 1, 2):
        left = number_words.read(lang, BREAK.split(parts[i - 1])[-1])
        right = number_words.read(lang, BREAK.split(parts[i + 1])[0])
        if left and right and (f := fact(left[-1], said[parts[i].lower()], right[0])):
            found.add(f)
    return found
