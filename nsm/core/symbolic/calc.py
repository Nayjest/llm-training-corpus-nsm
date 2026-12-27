"""Calculations: sums, differences, products and quotients answered with
the result alone where the prompt asks for it, and worked out in a
fixed skeleton of steps where it asks for the steps — tens then units,
long division, a product one digit at a time, an expression one
operation at a time.

    > Only the result: 37+48.
    < 85.
    > Step by step: 4*7+3, multiplication first.
    < 4*7=28 ; 28+3=31 ; 4*7+3=31.
"""

from __future__ import annotations

import math
import random
import re

from nsm.core.symbolic.base import (Kind, Record, ending, expr_in, expr_trace, long_division,
                                    mul_lines, number, numbers_in, tier, value_of)


def _expr(q: str) -> dict | None:
    found = expr_in(q)
    return {"expr": found} if found else None


def _parts(expr: str, op: str) -> list[int]:
    return [int(x) for x in expr.split(op)]


def _terms(rng: random.Random, low: int, high: int, top: int) -> str:
    while True:
        terms = [rng.randint(low, high) for _ in range(rng.choice((2, 2, 3) if top > 10 else (2, 3)))]
        if sum(terms) <= top:
            return "+".join(map(str, terms))


def _sub_small(rng: random.Random, i: int) -> dict:
    a = rng.randint(1, tier(i, (10, 50, 100, 100)))
    return {"expr": f"{a}-{rng.randint(0, a)}"}


def _mixed(rng: random.Random, i: int) -> dict:
    """A chain of sums and differences that stays at zero or above."""
    now = rng.randint(1, 20)
    expr = str(now)
    for _ in range(rng.choice((2, 3))):
        if rng.random() < 0.5:
            d = rng.randint(1, 30)
            expr, now = f"{expr}+{d}", now + d
        else:
            d = rng.randint(0, now)
            expr, now = f"{expr}-{d}", now - d
    return {"expr": expr}


def _compare(rng: random.Random, i: int) -> dict:
    top = tier(i, (10, 100, 1000, 10000))
    a = rng.randint(0, top)
    b = rng.randint(0, top)
    return {"seq": (a, b if b != a else b + 1)}


def _read_two(q: str) -> dict | None:
    found = tuple(int(x) for x in re.findall(r"(?<![\w=])\d+(?![\w])", q))
    return {"seq": found[:2]} if len(found) >= 2 else None


def _divide(rng: random.Random, sign: str) -> dict:
    b = rng.randint(2, 12)
    return {"expr": f"{b * rng.randint(1, 50) + rng.randint(0, b - 1)}{sign}{b}"}


def _add_column(r: Record) -> str:
    a, b = _parts(r.expr, "+")
    return (f"{a}+{b}={a // 10 * 10}+{b // 10 * 10}={a // 10 * 10 + b // 10 * 10} ; "
            f"{a % 10}+{b % 10}={a % 10 + b % 10} ; {a}+{b}={a + b}")


def _sub_column(r: Record) -> str:
    a, b = _parts(r.expr, "-")
    return (f"{a}-{b}={a // 10 * 10}-{b // 10 * 10}={a // 10 * 10 - b // 10 * 10} ; "
            f"{a % 10}-{b % 10}={a % 10 - b % 10} ; {a}-{b}={a - b}")


def _column_sub(rng: random.Random, i: int) -> dict:
    while True:
        a, b = rng.randint(21, 99), rng.randint(11, 99)
        if a >= b and a % 10 >= b % 10 and a // 10 >= b // 10:
            return {"expr": f"{a}-{b}"}


def _div_steps(r: Record) -> str:
    """Long division: 248//8 → 24//8=3 r0 ; 8//8=1 r0 ; 248//8=31 r0."""
    a, b = _parts(r.expr, "//")
    q, rem = divmod(a, b)
    return ending(long_division(a, b), f"{a}//{b}={q} r{rem}")


def _div_build(rng: random.Random, i: int) -> dict:
    """Divisors 2-12 and quotients 3-60, `div_floor`'s ranges: every
    division a long-division line needs then recurs inside other
    problems, as in the catalogue's `traces.WIDE` (the pilot's 2-9 and
    3-15 left half the held-out traces a line no train record shows)."""
    b = rng.randint(2, 12)
    return {"expr": f"{b * rng.randint(3, 60) + rng.randint(0, b - 1)}//{b}"}


def _powers_trace(r: Record) -> str:
    a, b = _parts(r.expr, "^")
    steps, v = [], a
    for _ in range(b - 1):
        steps.append(f"{v}*{a}={v * a}")
        v *= a
    return " ; ".join(steps)


def _scratch(r: Record) -> str:
    """One digit of the first number at a time, from its last, with a
    running sum: 3*47=141 ; 2*47=94 ; 141+940=1081 ; 23*47=1081."""
    a, b = _parts(r.expr, "*")
    return " ; ".join(mul_lines(a, b) + [f"{a}*{b}={a * b}"])


def _precedence(rng: random.Random, i: int) -> dict:
    a, b, c = (rng.randint(2, 30) for _ in range(3))
    return {"expr": rng.choice((f"{a}*{b}+{c}", f"{a}+{b}*{c}", f"{a}*{b}-{c}"))}


def _progression(rng: random.Random, i: int, nth: bool) -> dict:
    """First terms to 99 and steps to 30, as the catalogue's
    `traces.WIDE`: about 3,000 problems instead of the pilot's 198, so the
    sums of a trace recur across problems. A geometric one has first
    terms to 20 and ratios 2-3 where its terms are worked out up to n=9,
    and first terms to 99 and ratios 2-5 for the next term alone: 40
    such problems left the held-out ones unlearned."""
    if rng.random() < 0.5:
        a, d = rng.randint(1, 99), rng.randint(1, 30)
        seq = tuple(a + j * d for j in range(5))
        n = rng.randint(6, 12)
    else:
        if nth:
            a, d = rng.randint(1, 20), rng.randint(2, 3)
        else:
            a, d = rng.randint(1, 99), rng.randint(2, 5)
        seq = tuple(a * d ** j for j in range(5))
        n = rng.randint(6, 9)
    return {"seq": seq, "n": n} if nth else {"seq": seq}


def _rule(seq: tuple) -> tuple[list[str], str, int]:
    """The first two differences; if they differ, the first two ratios:
    the lines, «+» or «*», and the step."""
    d1, d2 = seq[1] - seq[0], seq[2] - seq[1]
    lines = [f"{seq[1]}-{seq[0]}={d1}", f"{seq[2]}-{seq[1]}={d2}"]
    if d1 == d2:
        return lines, "+", d1
    r = seq[1] // seq[0]
    return lines + [f"{seq[1]}//{seq[0]}={r}", f"{seq[2]}//{seq[1]}={seq[2] // seq[1]}"], "*", r


def _next(r: Record) -> str:
    _lines, op, d = _rule(r.seq)
    return str(r.seq[-1] + d if op == "+" else r.seq[-1] * d)


def _nth(r: Record) -> str:
    """The rule, then a term at a time from the last one shown: for
    3, 7, 11, 15, 19 and n=7, 7-3=4 ; 11-7=4 ; t6=19+4=23 ; t7=23+4=27 ; =27."""
    lines, op, d = _rule(r.seq)
    x = r.seq[-1]
    for i in range(len(r.seq) + 1, r.n + 1):
        after = x + d if op == "+" else x * d
        if op == "*" and len(str(x)) > 1:
            lines += mul_lines(x, d)
        lines.append(f"t{i}={x}{op}{d}={after}")
        x = after
    return " ; ".join(lines + [f"={x}"])


def _collatz(n: int) -> list[str]:
    """Every step numbered with the number it reaches: 1:3 ; 2:10 ; 3:5."""
    steps, x = [], n
    while x != 1:
        x = x // 2 if x % 2 == 0 else 3 * x + 1
        steps.append(f"{len(steps) + 1}:{x}")
    return steps


def _collatz_build(rng: random.Random, i: int) -> dict:
    cap = tier(i, (10, 15, 20, 25))
    while True:
        n = rng.randint(2, 1000)
        if len(_collatz(n)) <= cap:
            return {"value": n}


def _collatz_trace(r: Record) -> str:
    steps = _collatz(r.value)
    return " ; ".join(steps + [f"={len(steps)}"])


def _digit_number(rng: random.Random, i: int) -> dict:
    n = rng.randint(10, 10 ** tier(i, (3, 4, 6, 8)) - 1)
    return {"seq": tuple(int(c) for c in str(n))}


def _commas(r: Record) -> str:
    return ", ".join(map(str, r.seq))


def _kind(name, level, intent, build, answer, read=_expr, **more) -> Kind:
    return Kind(name, "calc", level, intent, build, answer, read, **more)


def _value(r: Record) -> str:
    return str(value_of(r.expr))


_read_seq = lambda q: (lambda s: {"seq": s} if s else None)(numbers_in(q))  # noqa: E731

KINDS = [
    _kind("add_ones", "L1", "result",
          lambda rng, i: {"expr": "+".join(["1"] * rng.randint(2, 10))}, _value,
          needs=("count_up", "continue_count")),
    _kind("add_ones_long", "L1", "result",
          lambda rng, i: {"expr": "+".join(["1"] * rng.randint(11, tier(i, (20, 30, 40, 50))))},
          _value, needs=("add_ones",)),
    _kind("add_small", "L1", "result", lambda rng, i: {"expr": _terms(rng, 0, 10, 10)}, _value,
          needs=("add_ones",)),
    _kind("add_100", "L1", "result", lambda rng, i: {"expr": _terms(rng, 1, 99, 100)}, _value,
          needs=("add_small",)),
    _kind("sub_small", "L1", "result", _sub_small, _value, needs=("add_small", "compare_vals")),
    _kind("mixed_addsub", "L1", "steps", _mixed, lambda r: expr_trace(r.expr),
          needs=("add_100", "sub_small"), steps=True),
    _kind("compare_vals", "L1", "bare", _compare, lambda r: str(max(r.seq)), _read_two,
          needs=("count_up",)),
    _kind("mul_table", "L1", "result",
          lambda rng, i: {"expr": f"{rng.randint(2, 10)}*{rng.randint(2, 10)}"}, _value,
          needs=("add_small",)),
    _kind("mul_as_add", "L1", "compute",
          lambda rng, i: {"expr": f"{rng.randint(2, 9)}*{rng.randint(2, 9)}"},
          lambda r: "+".join([r.expr.split("*")[1]] * int(r.expr.split("*")[0])),
          needs=("add_ones_long", "mul_table")),
    _kind("div_floor", "L2", "result", lambda rng, i: _divide(rng, "//"),
          lambda r: str(_parts(r.expr, "//")[0] // _parts(r.expr, "//")[1]),
          needs=("mul_table", "sub_small")),
    _kind("div_mod", "L2", "result", lambda rng, i: _divide(rng, "%"),
          lambda r: str(_parts(r.expr, "%")[0] % _parts(r.expr, "%")[1]),
          needs=("mul_table", "div_floor"), written="div_steps"),
    _kind("div_steps", "L2", "compute", _div_build, _div_steps,
          needs=("div_floor", "sub_small"), steps=True),
    _kind("mul_tens", "L2", "result",
          lambda rng, i: {"expr": f"{rng.randint(2, 99)}*{rng.choice((10, 20, 30, 100, 200, 300, 1000))}"},
          _value, needs=("mul_table", "count_up")),
    _kind("powers_small", "L2", "result",
          lambda rng, i: {"expr": f"{rng.randint(2, 10)}^{rng.randint(2, tier(i, (4, 5, 6, 6)))}"},
          lambda r: str(_parts(r.expr, "^")[0] ** _parts(r.expr, "^")[1]), needs=("mul_table",)),
    _kind("powers_trace", "L2", "compute",
          lambda rng, i: (lambda a: {"expr": f"{a}^{rng.randint(2, 4)}"})(rng.randint(2, 9)),
          _powers_trace, needs=("powers_small", "mul_table"), steps=True),
    _kind("digit_sum", "L2", "bare", _digit_number, lambda r: str(sum(r.seq)), _read_seq,
          needs=("add_small",)),
    _kind("digit_prod", "L2", "bare", _digit_number, lambda r: str(math.prod(r.seq)), _read_seq,
          needs=("mul_table",)),
    _kind("mul_large", "L3", "result",
          lambda rng, i: {"expr": f"{rng.randint(11, tier(i, (99, 999, 999, 9999)))}"
                                  f"*{rng.randint(2, tier(i, (9, 99, 99, 99)))}"},
          _value, needs=("mul_table", "add_100"), written="mul_large_scratch"),
    _kind("mul_large_scratch", "L3", "steps",
          lambda rng, i: {"expr": f"{rng.randint(12, tier(i, (99, 99, 999, 999)))}*{rng.randint(11, 99)}"},
          _scratch, needs=("mul_as_add", "add_100"), steps=True),
    _kind("add_column", "L3", "compute",
          lambda rng, i: {"expr": f"{rng.randint(11, 99)}+{rng.randint(11, 99)}"}, _add_column,
          needs=("add_100",), steps=True),
    _kind("sub_column", "L3", "compute", _column_sub, _sub_column,
          needs=("sub_small", "add_column"), steps=True),
    _kind("precedence_expr", "L3", "steps", _precedence, lambda r: expr_trace(r.expr),
          needs=("mul_table", "mixed_addsub"), steps=True),
    _kind("progressions_next", "L3", "continue", lambda rng, i: _progression(rng, i, False),
          _next, _read_seq, show=_commas, needs=("add_small", "mul_table")),
    _kind("progressions_nth", "L3", "steps", lambda rng, i: _progression(rng, i, True), _nth,
          lambda q: (lambda s, n: {"seq": s, "n": n} if len(s) >= 3 and n else None)(
              numbers_in(q), number("n", q)),
          show=_commas, needs=("progressions_next", "mul_table"), steps=True),
    _kind("factorial_val", "L4", "result", lambda rng, i: {"expr": f"{rng.randint(2, 12)}!"},
          lambda r: str(math.factorial(int(r.expr[:-1]))), needs=("mul_table",)),
    _kind("collatz_steps", "L4", "steps", _collatz_build, _collatz_trace,
          lambda q: (lambda v: {"value": v} if v else None)(number("value", q)),
          needs=("partition", "div_mod"), steps=True),
]
