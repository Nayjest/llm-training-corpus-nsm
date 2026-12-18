"""Written steps for the skills C1 could not teach in one pass.

Each trace is built from lines a model already learns alone (F4): a
one-digit product, a sum, a long-division step with a two-digit
dividend, a halving, a subtraction of the ring's size. Lines are joined
by " ; " and the last line states the answer, in the shape of the
corpus's own traces (`docs/symbolic.md`): `58//4=14 r2`, `= 1 1 0 0 1`.

    python -m experiments.catalogue.run --skill div_floor --arm trace --seed 0 --verbose
"""

from __future__ import annotations

import re
from typing import Callable


def mul_lines(a: int, b: int) -> list[str]:
    """a*b one digit of a at a time, from the right, with a running sum:
    `9*3=27 ; 2*3=6 ; 27+60=87`. A sign is settled in a last line."""
    if a < 0 or b < 0:
        return mul_lines(abs(a), abs(b)) + [f"{a}*{b}={a * b}"]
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
    (`24//8=3 r0 ; 8//8=1 r0`). Every line divides a number below 10*b."""
    digits = str(a)
    k = next((i for i in range(1, len(digits) + 1) if int(digits[:i]) >= b), len(digits))
    q, rest = divmod(int(digits[:k]), b)
    lines = [f"{digits[:k]}//{b}={q} r{rest}"]
    for c in digits[k:]:
        cur = rest * 10 + int(c)
        q, rest = divmod(cur, b)
        lines.append(f"{cur}//{b}={q} r{rest}")
    return lines


def ending(lines: list[str], last: str) -> str:
    """The lines and the answer line, which is left out when the last
    division already was the whole number (`21//5=4 r1`)."""
    return " ; ".join(lines + ([] if lines[-1] == last else [last]))


def div_trace(payload: dict, answer: str) -> str:
    a, op, b = re.fullmatch(r"(\d+)(//|%)(\d+)", payload["expr"]).groups()
    return ending(long_division(int(a), int(b)), f"{payload['expr']}={answer}")


def div_steps_trace(payload: dict, answer: str) -> str:
    a, b = payload["a"], payload["b"]
    q, r = divmod(a, b)
    return ending(long_division(a, b), f"{a}//{b}={q} r{r}")


def binary_enc_trace(payload: dict, answer: str) -> str:
    """Repeated halving, each line the number and its last bit, as the
    corpus's `binary_trace`; the bits are the last digits read upwards."""
    n, lines = payload["value"], []
    while n:
        lines.append(f"{n} r{n % 2}")
        n //= 2
    return " ; ".join(lines + [f"= {answer}"])


def base_trace(base: int) -> Callable[[dict, str], str]:
    """Repeated division by the base, as `binary_trace` and the corpus's
    octal and hexadecimal records write it: each line the number and its
    remainder (in decimal), then the digits read upwards (`42 r2 ; 5 r5 ; = 52`)."""
    def trace(payload: dict, answer: str) -> str:
        n, lines = payload["value"], []
        while n:
            lines.append(f"{n} r{n % base}")
            n //= base
        return " ; ".join(lines + [f"= {answer}"])
    return trace


def binary_dec_trace(payload: dict, answer: str) -> str:
    """Horner's rule: double, then add the next bit."""
    bits = payload["seq"]
    acc, lines = bits[0], [str(bits[0])]
    for bit in bits[1:]:
        lines.append(f"{acc}*2+{bit}={acc * 2 + bit}")
        acc = acc * 2 + bit
    return " ; ".join(lines + [f"={answer}"])


def mul_large_trace(payload: dict, answer: str) -> str:
    a, b = map(int, payload["expr"].split("*"))
    return " ; ".join(mul_lines(a, b) + [f"{a}*{b}={answer}"])


def binary_op(x: int, op: str, y: int) -> tuple[list[str], int]:
    if op == "*":
        return mul_lines(x, y) + ([f"{x}*{y}={x * y}"] if len(str(abs(x))) > 1 else []), x * y
    value = x + y if op == "+" else x - y
    return [f"{x}{op}{y}={value}"], value


def expr_trace(payload: dict, answer: str) -> str:
    """Innermost brackets first, then products, then sums, left to right;
    each product written one digit at a time."""
    expr, lines = payload["expr"], []
    num = r"-?\d+"
    while True:
        inner = re.search(rf"\(({num})([+\-*])({num})\)", expr)
        if inner:
            got, value = binary_op(int(inner[1]), inner[2], int(inner[3]))
            lines += got
            expr = expr[:inner.start()] + str(value) + expr[inner.end():]
            continue
        prod = re.search(rf"(?<![\d)])({num})\*({num})", expr)
        if prod:
            got, value = binary_op(int(prod[1]), "*", int(prod[2]))
            lines += got
            expr = expr[:prod.start()] + str(value) + expr[prod.end():]
            continue
        flat = re.fullmatch(rf"({num})([+\-])(\d+)(.*)", expr)
        if not flat:
            break
        got, value = binary_op(int(flat[1]), flat[2], int(flat[3]))
        lines += got
        expr = str(value) + flat[4]
    return " ; ".join(lines + [f"{payload['expr']}={answer}"])


def shift_trace(payload: dict, answer: str) -> str:
    """A left shift doubles, and drops 256 when the byte overflows; a right
    shift halves, dropping the remainder."""
    n, op, k = re.fullmatch(r"(\d+)(<<|>>)(\d+)", payload["expr"]).groups()
    x, lines = int(n), []
    for _ in range(int(k)):
        if op == "<<":
            lines.append(f"{x}*2={x * 2}")
            x *= 2
            if x >= 256:
                lines.append(f"{x}-256={x - 256}")
                x -= 256
        else:
            lines.append(f"{x}//2={x // 2} r{x % 2}")
            x //= 2
    return " ; ".join(lines + [f"{payload['expr']}={answer}"])


def sub_lines(a: int, b: int) -> list[str]:
    """a-b for a >= b: in one line below 100, else one column at a time
    from the right, a borrowed ten written into the column it lends to:
    `336-84` → `6-4=2 ; 13-8=5 ; 2-0=2 ; 336-84=252`."""
    if a < 100:
        return [f"{a}-{b}={a - b}"]
    da, db = str(a)[::-1], str(b)[::-1].ljust(len(str(a)), "0")
    lines, borrow = [], 0
    for x, y in zip(map(int, da), map(int, db)):
        x -= borrow
        borrow = int(x < y)
        lines.append(f"{x + 10 * borrow}-{y}={x + 10 * borrow - y}")
    return lines + [f"{a}-{b}={a - b}"]


def add_lines(a: int, b: int) -> list[str]:
    """a+b: in one line below 100, else one column at a time from the
    right, a carried one added into the next column's first digit:
    `187+96` → `7+6=13 ; 9+9=18 ; 2+0=2 ; 187+96=283`."""
    if a < 100 and b < 100:
        return [f"{a}+{b}={a + b}"]
    width = max(len(str(a)), len(str(b)))
    da, db = str(a)[::-1].ljust(width, "0"), str(b)[::-1].ljust(width, "0")
    lines, carry = [], 0
    for x, y in zip(map(int, da), map(int, db)):
        lines.append(f"{x + carry}+{y}={x + carry + y}")
        carry = (x + carry + y) // 10
    return lines + [f"{a}+{b}={a + b}"]


def rule_lines(seq: list[int]) -> tuple[list[str], str, int]:
    """The step between the first two terms, and whether adding it again
    gives the third; if not, the ratio, found by multiplying the first
    term by 2, 3, ... until it gives the second. Every line is a column
    fact or a one-digit product, never a long subtraction or division."""
    d = seq[1] - seq[0]
    lines = sub_lines(seq[1], seq[0]) + add_lines(seq[1], d)
    if seq[1] + d == seq[2]:
        return lines, "+", d
    r = 2
    while True:
        if len(str(seq[0])) > 1:
            lines += mul_lines(seq[0], r)
        lines.append(f"{seq[0]}*{r}={seq[0] * r}")
        if seq[0] * r == seq[1]:
            return lines, "*", r
        r += 1


def progression_trace(payload: dict, answer: str) -> str:
    """Find the rule, then step from the last shown term: `t6=30+5=35`,
    a sum or product of big numbers written column by column first."""
    seq = payload["seq"]
    lines, op, d = rule_lines(seq)
    x, last = seq[-1], payload.get("n", len(seq) + 1)
    for i in range(len(seq) + 1, last + 1):
        nxt = x + d if op == "+" else x * d
        if op == "*" and len(str(x)) > 1:
            lines += mul_lines(x, d)
        elif op == "+":
            lines += add_lines(x, d)[:-1]
        lines.append(f"t{i}={x}{op}{d}={nxt}")
        x = nxt
    return " ; ".join(lines + [f"={answer}"])


def ring_trace(payload: dict, answer: str) -> str:
    """Add the move, then add or take away the ring's size until the
    position is on the ring."""
    size, x = payload["size"], payload["pos"] + payload["moves"]
    lines = [f"{payload['pos']}{payload['moves']:+d}={x}"]
    while x < 0:
        lines.append(f"{x}+{size}={x + size}")
        x += size
    while x >= size:
        lines.append(f"{x}-{size}={x - size}")
        x -= size
    return " ; ".join(lines + [f"={answer}"])


def collatz_trace(payload: dict, answer: str) -> str:
    """Every step numbered: `1:486 ; 2:243 ; 3:730`; the answer is the
    number of the step that reaches 1. About a sixth of these traces are
    longer than the 1,024-byte context; such records are drawn again, so
    the longest runs are neither trained nor tested."""
    x, i, lines = payload["value"], 0, []
    while x != 1:
        x = x // 2 if x % 2 == 0 else 3 * x + 1
        i += 1
        lines.append(f"{i}:{x}")
    return " ; ".join(lines + [f"={answer}"])


TRACES: dict[str, Callable[[dict, str], str]] = {
    "div_floor": div_trace,
    "div_mod": div_trace,
    "div_steps": div_steps_trace,
    "binary_enc": binary_enc_trace,
    "binary_dec": binary_dec_trace,
    "oct_enc": base_trace(8),
    "hex_enc": base_trace(16),
    "mul_large": mul_large_trace,
    "precedence_expr": expr_trace,
    "paren_expr": expr_trace,
    "shift_byte": shift_trace,
    "progressions_next": progression_trace,
    "progressions_nth": progression_trace,
    "ring_direct": ring_trace,
    "collatz_steps": collatz_trace,
}

def wide_div_steps(rng) -> tuple[dict, str]:
    """div_steps over the divisors and quotients of `div_floor` (2–12,
    3–60) instead of the pilot's (2–9, 3–15): every two-digit division a
    trace line needs then recurs inside larger problems."""
    b, q = rng.randint(2, 12), rng.randint(3, 60)
    r = rng.randint(0, b - 1)
    a = b * q + r
    return {"expr": f"{a}//{b}", "a": a, "b": b}, f"{a}//{b}={q} r{r}"


def wide_progression(nth: bool) -> Callable:
    """Progressions with first terms to 99 and steps to 30 (the pilot: 20
    and 9): about 3,000 arithmetic problems instead of 180, so the sums
    and differences of a trace recur. Geometric next terms: first terms
    to 99 and ratios to 5 (396 problems; with the pilot's 40, the few
    held out are never learned); geometric n-th terms keep first terms
    to 20 and ratios 2–3, which n = 6..9 makes 160 problems."""
    def draw(rng) -> tuple[dict, str]:
        if rng.random() < 0.5:
            a, d = rng.randint(1, 99), rng.randint(1, 30)
            seq = [a + i * d for i in range(5)]
            payload = {"seq": seq, "sep": ", ", "kind": "arith", "d": d}
            at = rng.randint(6, 12) if nth else 6
        else:   # the next term: 396 geometric problems; the n-th: 40, times n = 6..9
            a, d = (rng.randint(1, 20), rng.randint(2, 3)) if nth else (rng.randint(1, 99), rng.randint(2, 5))
            seq = [a * d ** i for i in range(5)]
            payload = {"seq": seq, "sep": ", ", "kind": "geom", "d": d}
            at = rng.randint(6, 9) if nth else 6
        if nth:
            payload["n"] = at
        x = seq[0] + (at - 1) * d if payload["kind"] == "arith" else seq[0] * d ** (at - 1)
        return payload, str(x)
    return draw


# Wider generators for skills whose pilot universe is so small that a
# held-out problem's trace has lines no training record shows (F16).
WIDE: dict[str, Callable] = {
    "div_steps": wide_div_steps,
    "progressions_next": wide_progression(False),
    "progressions_nth": wide_progression(True),
}

COUNT_WORDS = {1: "one", 2: "two"}

# Prompt notes that make an answer decidable (rule 13): the pilot's
# `continue_count` writes one or two numbers and never says which (F12).
NOTES: dict[str, Callable[[dict, str], str]] = {
    "continue_count": lambda payload, answer: f" Write the next {COUNT_WORDS[len(answer.split())]}.",
}

LINE = re.compile(r"^(?:t\d+=)?(-?\d+)(\+|-|\*|//)(-?\d+)=(-?\d+)(?: r(\d+))?$")
HORNER = re.compile(r"^(\d+)\*2\+([01])=(\d+)$")


def check(trace: str) -> list[str]:
    """The lines whose arithmetic is wrong (an empty list when every
    `x op y=z` line holds). Lines of other shapes are not checked here."""
    bad = []
    for line in trace.split(" ; "):
        h = HORNER.match(line)
        if h:
            if int(h[3]) != int(h[1]) * 2 + int(h[2]):
                bad.append(line)
            continue
        m = LINE.match(line)
        if not m:
            continue
        x, op, y, z, r = int(m[1]), m[2], int(m[3]), int(m[4]), m[5]
        if op == "//":
            q, rem = divmod(x, y)
            ok = z == q and (r is None or int(r) == rem)
        else:
            ok = z == {"+": x + y, "-": x - y, "*": x * y}[op]
        if not ok:
            bad.append(line)
    return bad
