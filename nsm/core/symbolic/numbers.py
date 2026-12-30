"""Numbers: bases two, eight and sixteen both ways, bits and bytes,
powers of two, primes and divisors.

    > Show the steps: Write value=300 in hexadecimal, dividing by 16 and keeping each remainder.
    < 300 r12 ; 18 r2 ; 1 r1 ; = 12C.
    > Is value=91 a prime number?
    < No.
"""

from __future__ import annotations

import math
import random
import re

from nsm.core.symbolic.base import (Kind, Record, expr_in, is_prime, number, numbers_in,
                                    slot, spaced, tier)


def _value(q: str) -> dict | None:
    found = number("value", q)
    return {"value": found} if found is not None else None


def _divisions(n: int, base: int) -> str:
    """Divided by the base until nothing is left, each remainder kept,
    then the digits from the last remainder: 13 r1 ; 6 r0 ; 3 r1 ; 1 r1."""
    steps, x = [], n
    while x > 0:
        steps.append(f"{x} r{x % base}")
        x //= base
    return " ; ".join(steps)


def _in_base(n: int, base: int) -> str:
    return {2: format(n, "b"), 8: format(n, "o"), 16: format(n, "X")}[base]


def _binary_trace(r: Record) -> str:
    return _divisions(r.value, 2) + f" ; = {' '.join(format(r.value, 'b'))}"


def _trace(base: int):
    return lambda r: _divisions(r.value, base) + f" ; = {_in_base(r.value, base)}"


def _bits(r: Record) -> str:
    """Doubled, then the next bit added: 1 ; 1*2+0=2 ; 2*2+1=5 ; =5."""
    bits = [int(x) for x in r.seq]
    acc, lines = bits[0], [str(bits[0])]
    for bit in bits[1:]:
        lines.append(f"{acc}*2+{bit}={acc * 2 + bit}")
        acc = acc * 2 + bit
    return " ; ".join(lines + [f"={acc}"])


def _gcd_pair(rng: random.Random, i: int) -> dict:
    """Two numbers to 200 with a divisor drawn first, then a multiple of
    it each: two numbers drawn alone have no divisor but 1 in about
    six pairs of ten, so «1» would be the safe answer."""
    while True:
        g = rng.randint(1, 30)
        a, b = (g * rng.randint(1, 200 // g) for _ in range(2))
        if a != b and min(a, b) > 1:
            return {"expr": f"gcd({a},{b})"}


def _partition(rng: random.Random, i: int) -> dict:
    while True:
        k = rng.choice((2, 3))
        seq = tuple(rng.sample(range(1, 100), rng.randint(5, 10)))
        if any(x % k == 0 for x in seq) and any(x % k for x in seq):
            return {"seq": seq, "k": k}


def _parted(r: Record) -> str:
    yes = [x for x in r.seq if x % r.k == 0]
    no = [x for x in r.seq if x % r.k]
    return f"{spaced(yes, ', ')} | {spaced(no, ', ')}"


def _shift(rng: random.Random, i: int) -> dict:
    n, k = rng.randint(0, 127), rng.randint(1, 3)
    return {"expr": f"{n}{rng.choice(('<<', '>>'))}{k}"}


def _shifted(r: Record) -> str:
    """A left shift doubles, and takes 256 away when the byte overflows;
    a right shift halves and drops the remainder: 26<<3 → 26*2=52 ;
    52*2=104 ; 104*2=208 ; 26<<3=208."""
    n, op, k = re.fullmatch(r"(\d+)(<<|>>)(\d+)", r.expr).groups()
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
    return " ; ".join(lines + [f"{r.expr}={x}"])


def _hex(q: str) -> dict | None:
    found = re.findall(r"(?<![\w])[0-9A-F]+(?![\w])", q)
    return {"expr": max(found, key=len)} if found else None


def _kind(name, level, intent, build, answer, read=_value, **more) -> Kind:
    return Kind(name, "numbers", level, intent, build, answer, read, **more)


KINDS = [
    _kind("bytes_of_char", "L0", "list",
          lambda rng, i: {"char": rng.choice("aAzZ09éüñçßабвгдєжз漢あ")},
          lambda r: " ".join(map(str, r.char.encode("utf-8"))),
          lambda q: (lambda c: {"char": c} if c else None)(slot("char", q, r"\S")),
          needs=("copy_digits",)),
    _kind("binary_enc", "L2", "result",
          lambda rng, i: {"value": rng.randint(2, tier(i, (31, 255, 1023, 4095)))},
          lambda r: " ".join(format(r.value, "b")), needs=("div_mod", "partition"), written="binary_trace"),
    _kind("binary_dec", "L2", "steps",
          lambda rng, i: {"seq": tuple(int(c) for c in format(
              rng.randint(2, tier(i, (31, 63, 127, 255))), "b"))},
          _bits, lambda q: (lambda s: {"seq": s} if s else None)(numbers_in(q)),
          needs=("copy_digits",), steps=True),
    _kind("binary_trace", "L2", "list",
          lambda rng, i: {"value": rng.randint(2, tier(i, (31, 63, 127, 255)))}, _binary_trace,
          needs=("binary_enc", "div_mod"), steps=True),
    _kind("hex_enc", "L2", "steps",
          lambda rng, i: {"value": rng.randint(2, tier(i, (255, 4095, 65535, 65535)))}, _trace(16),
          needs=("div_mod",), steps=True),
    _kind("oct_enc", "L2", "steps",
          lambda rng, i: {"value": rng.randint(2, tier(i, (63, 511, 4095, 4095)))}, _trace(8),
          needs=("div_mod",), steps=True),
    _kind("hex_dec", "L2", "bare", lambda rng, i: {"expr": format(rng.randint(1, 4095), "X")},
          lambda r: str(int(r.expr, 16)), _hex, needs=("copy_letters",)),
    _kind("powers_two", "L2", "compute", lambda rng, i: {"expr": f"2^{tier(i, (4, 6, 8, 10, 12))}"},
          lambda r: str(2 ** int(r.expr.split("^")[1])),
          lambda q: (lambda e: {"expr": e} if e else None)(expr_in(q)), needs=("mul_table",)),
    _kind("primes_list", "L2", "bare",
          lambda rng, i: {"value": rng.randint(10, tier(i, (20, 50, 100, 100)))},
          lambda r: " ".join(str(p) for p in range(2, r.value + 1) if is_prime(p)),
          needs=("div_mod",)),
    _kind("is_prime", "L2", "judge",
          lambda rng, i: {"value": rng.randint(2, tier(i, (50, 100, 200, 500)))},
          lambda r: is_prime(r.value), needs=("div_mod", "primes_list")),
    _kind("partition", "L2", "bare", _partition, _parted,
          lambda q: (lambda s, k: {"seq": s, "k": k} if s and k else None)(numbers_in(q), number("k", q)),
          show=lambda r: spaced(r.seq, ", "), needs=("div_mod",)),
    _kind("gcd_small", "L3", "compute", _gcd_pair,
          lambda r: str(math.gcd(*map(int, r.expr[4:-1].split(",")))),
          lambda q: (lambda m: {"expr": m.group(0)} if m else None)(re.search(r"gcd\(\d+,\d+\)", q)),
          needs=("div_mod", "primes_list")),
    _kind("bits_bytes", "L3", "bare", lambda rng, i: {"value": rng.randint(1, 255)},
          lambda r: str(len(format(r.value, "b"))), needs=("binary_enc", "powers_two")),
    _kind("shift_byte", "L3", "steps", _shift, _shifted,
          lambda q: (lambda m: {"expr": m.group(0)} if m else None)(re.search(r"\d+(?:<<|>>)\d+", q)),
          needs=("bits_bytes",), steps=True),
]
