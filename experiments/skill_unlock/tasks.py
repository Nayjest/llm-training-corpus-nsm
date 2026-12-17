"""Canonical-format skill generators for the unlock experiment.

Every number is written least-significant digit first ("reversed") and
zero-padded to a fixed width, so a digit's place is its position: the
format the small-transformer arithmetic literature found learnable
(Lee et al. 2023). A record is a (prompt, output) pair of plain strings;
the loss is on the output.

Skills, bottom up (n = digits of a, m = digits of b, W = n + m):

    fact    a*b=        one-digit times table, all 100 facts (knowledge)
    mul1    A*b=P       n-digit by one digit, P has n+1 digits
    add     X+Y=S       W-digit addition, sum < 10**W
    direct  A*B=#C      n-by-m product, answer only
    trace   A*B=<calls and sums>#C
            one mul1 call per digit of B, then running sums whose lines
            are exactly add records: the target's steps are its
            prerequisites, written the same way.
    copy    A=A         copy a number (glue: the trace restates operands)
    pick    B@j=d       the j-th digit of B (glue: the trace selects b_j)

`trace_units` splits a trace into lines so that stepwise
internalisation can drop them from the front, one unit per stage,
until only the direct answer is left.

Standard library only; one seed gives the same record everywhere.
"""

from __future__ import annotations

import random
import zlib


def rev(x: int, width: int) -> str:
    """x as `width` digits, least significant first."""
    return num(x, width, "lsb")


def num(x: int, width: int, order: str = "lsb") -> str:
    """x as `width` zero-padded digits; `lsb` writes them reversed."""
    s = str(x).zfill(width)
    if len(s) > width:
        raise ValueError(f"{x} does not fit {width} digits")
    return s[::-1] if order == "lsb" else s


def is_test(key: str) -> bool:
    """One combination in 16 is test-only (by a hash of the operands).
    Keys of commutative operations put the smaller operand first, so that
    a test pair's mirror (b*a for a*b) is test-only too."""
    return zlib.crc32(key.encode()) % 16 == 0


def draw_pair(rng: random.Random, n: int, m: int, split: str) -> tuple[int, int]:
    while True:
        a, b = rng.randrange(10 ** n), rng.randrange(10 ** m)
        if is_test(f"{min(a, b)}*{max(a, b)}") == (split == "test"):
            return a, b


def fact(rng, n, m, split):
    # knowledge, not an algorithm: train and test on the same 100 facts
    a, b = rng.randrange(10), rng.randrange(10)
    return f"{a}*{b}=", rev(a * b, 2)


def mul1(rng, n, m, split):
    while True:
        a, b = rng.randrange(10 ** n), rng.randrange(10)
        if is_test(f"{a}x{b}") == (split == "test"):
            return f"{rev(a, n)}*{b}=", rev(a * b, n + 1)


def add(rng, n, m, split):
    w = n + m
    while True:
        s = rng.randrange(10 ** w)
        x = rng.randrange(s + 1)
        y = s - x
        if is_test(f"{min(x, y)}+{max(x, y)}") == (split == "test"):
            return f"{rev(x, w)}+{rev(y, w)}=", rev(s, w)


def copy(rng, n, m, split):
    w = n + m
    x = rng.randrange(10 ** w)
    return f"{rev(x, w)}=", rev(x, w)


def pick(rng, n, m, split):
    b = rng.randrange(10 ** m)
    j = rng.randrange(m)
    return f"{rev(b, m)}@{j}=", rev(b, m)[j]


def trace_units(a: int, b: int, n: int, m: int, order: str = "lsb",
                style: str = "fine") -> list[str]:
    """The trace as units.

    fine:   m calls `A*d=P` (n digits by one digit), then m-1 running
            sums `S+P=S'`: every unit is a drill record.
    coarse: the earlier experiment's scratchpad, generalised: n calls
            `d*B=P` (one digit by the whole of B), then one sum of all
            shifted partial products at once.
    """
    w = n + m
    f = lambda x, width: num(x, width, order)
    if style == "coarse":
        da = [(a // 10 ** i) % 10 for i in range(n)]
        units = [f"{d}*{f(b, m)}={f(d * b, m + 1)};" for d in da]
        parts = [f(d * b * 10 ** i, w) for i, d in enumerate(da)]
        return units + ["+".join(parts) + f"={f(a * b, w)};"]
    digits = [(b // 10 ** j) % 10 for j in range(m)]
    units = [f"{f(a, n)}*{d}={f(a * d, n + 1)};" for d in digits]
    s = a * digits[0]
    for j in range(1, m):
        p = a * digits[j] * 10 ** j
        units.append(f"{f(s, w)}+{f(p, w)}={f(s + p, w)};")
        s += p
    assert s == a * b
    return units


def target(rng, n, m, split, drop: int = 0, order: str = "lsb", style: str = "fine"):
    """The n-by-m product with the first `drop` trace units removed
    (drop=0: full trace; drop >= the unit count: the direct answer)."""
    a, b = draw_pair(rng, n, m, split)
    units = trace_units(a, b, n, m, order, style)[drop:]
    f = lambda x, width: num(x, width, order)
    return f"{f(a, n)}*{f(b, m)}=", "".join(units) + "#" + f(a * b, n + m)


def direct(rng, n, m, split):
    return target(rng, n, m, split, drop=10 ** 6)


THOUGHTS = ("full", "sums", "products", "none", "nocopy")


def thought(rng, n, m, split, detail: str = "full"):
    """The n-by-m product with a thinking part of a given detail:
    full      every call and every running sum (the trace)
    sums      the running sums only: each partial product is worked out
              in one pass and first written as an operand of a sum
    products  the calls only: all partial products are summed in one pass
    none      the answer only (direct)
    nocopy    every call and every sum, but a call does not restate the
              operand: `*d=P;` instead of `A*d=P;`, so no line copies a
              number whose length depends on the shape"""
    a, b = draw_pair(rng, n, m, split)
    units = trace_units(a, b, n, m)
    if detail == "nocopy":
        units = ["*" + u.split("*", 1)[1] for u in units[:m]] + units[m:]
    units = {"sums": units[m:], "products": units[:m], "none": []}.get(detail, units)
    return f"{rev(a, n)}*{rev(b, m)}=", "".join(units) + "#" + rev(a * b, n + m)


def trace(rng, n, m, split):
    return target(rng, n, m, split, drop=0)


DRILLS = {"fact": fact, "mul1": mul1, "add": add, "copy": copy, "pick": pick}
TASKS = {**DRILLS, "direct": direct, "trace": trace}


def scrambled(make, seed: int = 12345):
    """Same prompts and answer shapes, answers mapped through a fixed
    digit permutation: format exposure without the arithmetic."""
    perm = list("0123456789")
    random.Random(seed).shuffle(perm)
    table = str.maketrans("0123456789", "".join(perm))

    def made(rng, n, m, split):
        p, o = make(rng, n, m, split)
        return p, o.translate(table)
    return made


def answer_of(output: str) -> str:
    """The final answer: after '#' for targets, the whole output for drills."""
    return output.rsplit("#", 1)[-1]


if __name__ == "__main__":
    rng = random.Random(0)
    for name, make in TASKS.items():
        p, o = make(rng, 3, 3, "train")
        print(f"{name:7s} {p}{o}")
    for k in range(6):
        p, o = target(random.Random(1), 3, 3, "train", drop=k)
        print(f"drop={k} {p}{o}")
