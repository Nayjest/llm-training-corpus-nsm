"""Sequences: copy a sequence in the format it is written in, mirror and
reverse it, count, find a symbol and edit by position, then a walk on
a ring, told at once or a move a turn.

    > Repeat exactly: The digits, joined by long arrows, are 4-->0-->9.
    < 4-->0-->9.
    > Write: In 3 8 1 6, swap the digit at position n=2 with the next one.
    < 3 1 8 6.
"""

from __future__ import annotations

import random

from nsm.core.symbolic.base import (LETTERS, Kind, Record, digits, number, numbers_in,
                                    seq_in, slot, spaced, symbols_in, tier)

COPY = (4, 8, 12, 16)
EDIT = (4, 6, 10, 14)
FIND = (5, 10, 16, 24)
SHORT = (3, 5, 8, 12)


def _seq(r: Record) -> list[str]:
    return [str(x) for x in r.seq]


def _copy(sep: str, read=None) -> dict:
    """A copy kind: the sequence written with `sep`, read back by
    putting spaces where `sep` stands."""
    def back(q: str) -> dict | None:
        seq = seq_in(q.replace(sep, " ") if sep.strip() else q)
        return {"seq": tuple(map(int, seq))} if seq else None
    return {"show": lambda r: spaced(r.seq, sep), "answer": lambda r: spaced(r.seq, sep),
            "read": read or back}


def _symbols(rng: random.Random, i: int, pool: str) -> dict:
    return {"seq": tuple(rng.choice(pool) for _ in range(tier(i, COPY)))}


def _read_symbols(q: str) -> dict | None:
    seq = symbols_in(q)
    return {"seq": tuple(int(x) if x.isdigit() else x for x in seq)} if seq else None


def _read_packed(q: str) -> dict | None:
    import re
    runs = re.findall(r"(?<![\w=])\d{2,}(?![\w])", q)
    return {"seq": tuple(map(int, max(runs, key=len)))} if runs else None


def _packed(rng: random.Random, i: int) -> dict:
    seq = list(digits(rng, tier(i, (4, 6, 8, 12))))
    seq[0] = seq[0] or rng.randint(1, 9)
    return {"seq": tuple(seq)}


def _count_up(rng: random.Random, i: int) -> dict:
    n = tier(i, (5, 12, 20, 30))
    sep = rng.choice((" ", ", ", "\n"))
    if sep == "\n":                  # an answer of many lines is no corpus record
        sep = rng.choice((" ", ", "))
    return {"n": n, "sep": sep}


def _count_text(r: Record) -> str:
    return r.sep.join(str(x) for x in range(1, r.n + 1))


def _read_count(q: str) -> dict | None:
    n, sep = number("n", q), slot("sep", q, r",|space|newline")
    return {"n": n, "sep": {",": ", ", "newline": "\n"}.get(sep or "", " ")} if n else None


def _read(*names: str, need_seq: bool = True):
    """A reader of the sequence and the slots `names` (n, ins, target)."""
    def back(q: str) -> dict | None:
        out = {"seq": numbers_in(q)}
        if need_seq and not out["seq"]:
            return None
        for name in names:
            found = number(name, q) if name == "n" else slot(name, q)
            if found is None:
                return None
            out[name] = found
        return out
    return back


def _indexed(r: Record) -> str:
    return " ".join(f"{i}:{x}" for i, x in enumerate(r.seq, 1))


def _read_indexed(*names: str):
    import re

    def back(q: str) -> dict | None:
        pairs = sorted((int(i), int(x)) for i, x in re.findall(r"(?<![\w=])(\d+):(\d)", q))
        if not pairs:
            return None
        out = {"seq": tuple(x for _i, x in pairs)}
        for name in names:
            found = number(name, q) if name == "n" else slot(name, q)
            if found is None:
                return None
            out[name] = found
        return out
    return back


def _target(rng: random.Random, i: int, sizes: tuple = EDIT) -> dict:
    seq = digits(rng, tier(i, sizes))
    return {"seq": seq, "target": str(rng.choice(seq))}


def _period(seq: list[str]) -> int:
    return next(p for p in range(1, len(seq) + 1)
                if all(seq[j] == seq[j % p] for j in range(len(seq))))


def _cyclic(rng: random.Random, i: int) -> dict:
    unit = digits(rng, rng.randint(2, 4))
    shown = max(tier(i, (5, 8, 12, 16)), 2 * len(unit))
    return {"seq": tuple(unit[j % len(unit)] for j in range(shown))}


def _after(seq: list[str], target: str, ins: str) -> list[str]:
    return [y for x in seq for y in ([x, ins] if x == target else [x])]












def _differs(rng: random.Random, i: int, *, swap: bool) -> dict:
    """An edit that changes something: the digit put in is another,
    the two swapped are not the same."""
    while True:
        seq = digits(rng, tier(i, EDIT))
        if swap:
            n = rng.randint(1, len(seq) - 1)
            if seq[n - 1] != seq[n]:
                return {"seq": seq, "n": n}
        else:
            n, ins = rng.randint(1, len(seq)), rng.randint(0, 9)
            if seq[n - 1] != ins:
                return {"seq": seq, "n": n, "ins": str(ins)}


def _delete_all(rng: random.Random, i: int) -> dict:
    while True:
        found = _target(rng, i)
        if any(str(x) != found["target"] for x in found["seq"]):
            return found


def _insert_at(seq: list[str], n: int, ins: str) -> str:
    return " ".join([*seq[:n - 1], ins, *seq[n - 1:]])


def _swapped(r: Record) -> str:
    seq = _seq(r)
    seq[r.n - 1], seq[r.n] = seq[r.n], seq[r.n - 1]
    return " ".join(seq)


def _replaced(r: Record) -> str:
    seq = _seq(r)
    seq[r.n - 1] = r.ins
    return " ".join(seq)


def _between(r: Record) -> str:
    seq = _seq(r)
    out = [seq[0]]
    for x in seq[1:]:
        out += [r.ins, x]
    return " ".join(out)


def _marked(r: Record) -> str:
    seq = _seq(r)
    at = [str(j) for j, x in enumerate(seq, 1) if x == r.target]
    return f"{' '.join(at)} ; {' '.join(_after(seq, r.target, r.ins))}"


def _sort(rng: random.Random, i: int) -> dict:
    return {"seq": tuple(rng.randint(0, 99) for _ in range(tier(i, (4, 5, 6, 8))))}


def _kind(name, level, intent, build, answer, read, **more) -> Kind:
    return Kind(name, "sequences", level, intent, build, answer, read, **more)


def _digits_of(sizes: tuple):
    return lambda rng, i: {"seq": digits(rng, tier(i, sizes))}


_read_seq = _read()

KINDS = [
    _kind("copy_spaced", "L0", "repeat", lambda rng, i: _symbols(rng, i, "0123456789" + LETTERS),
          lambda r: spaced(r.seq), _read_symbols),
    _kind("copy_comma", "L0", "repeat", _digits_of(COPY), **_copy(", ")),
    _kind("copy_digits", "L0", "repeat", _digits_of(COPY), **_copy(" ")),
    _kind("copy_letters", "L0", "repeat", lambda rng, i: _symbols(rng, i, LETTERS),
          lambda r: spaced(r.seq), _read_symbols),
    _kind("copy_packed", "L0", "repeat", _packed, **_copy("", _read_packed)),
    _kind("copy_dash", "L0", "repeat", _digits_of(COPY), **_copy(" - "), needs=("copy_digits",)),
    _kind("copy_arrow", "L0", "repeat", _digits_of(COPY), **_copy(" -> "), needs=("copy_dash",)),
    _kind("copy_arrow_tight", "L0", "repeat", _digits_of(COPY),
          **_copy("->", lambda q: _copy(" ")["read"](q.replace("->", " "))), needs=("copy_dash",)),
    _kind("copy_arrow_long", "L0", "repeat", _digits_of(COPY),
          **_copy("-->", lambda q: _copy(" ")["read"](q.replace("-->", " "))),
          needs=("copy_arrow_tight",)),
    _kind("copy_bytes", "L0", "repeat",
          lambda rng, i: {"seq": tuple(rng.randint(0, 255) for _ in range(tier(i, (4, 6, 8, 12))))},
          **_copy(", "), needs=("copy_digits", "copy_comma")),
    _kind("mirror_digits", "L0", "repeat", _digits_of((2, 3, 4, 6)),
          lambda r: " ".join([*_seq(r), *reversed(_seq(r))]), _read_seq, needs=("copy_digits",)),
    _kind("reverse_seq", "L0", "reverse", _digits_of(SHORT),
          lambda r: " ".join(reversed(_seq(r))), _read_seq, needs=("copy_digits",)),
    _kind("count_up", "L0", "list", _count_up, _count_text, _read_count,
          show=_count_text, needs=("copy_digits",)),
    _kind("continue_count", "L0", "continue",
          lambda rng, i: (lambda s: {"seq": tuple(range(s, s + tier(i, SHORT)))})(rng.randint(0, 20)),
          lambda r: str(r.seq[-1] + 1), _read_seq, needs=("count_up",)),
    _kind("duplicate_each", "L0", "list", _digits_of(SHORT),
          lambda r: " ".join(x for x in _seq(r) for _ in (0, 1)), _read_seq, needs=("copy_spaced",)),
    _kind("nth_symbol", "L0", "bare",
          lambda rng, i: (lambda s: {"seq": s, "n": rng.randint(1, len(s))})(digits(rng, tier(i, FIND))),
          lambda r: _seq(r)[r.n - 1], _read("n"), needs=("copy_spaced", "count_up")),
    _kind("nth_indexed", "L0", "bare",
          lambda rng, i: (lambda s: {"seq": s, "n": rng.randint(1, len(s))})(digits(rng, tier(i, FIND))),
          lambda r: _seq(r)[r.n - 1], _read_indexed("n"), show=_indexed,
          needs=("nth_symbol", "copy_spaced")),
    _kind("find_symbol", "L0", "bare",
          lambda rng, i: (lambda s: {"seq": s, "target": str(s[rng.randrange(len(s))])})(
              digits(rng, tier(i, FIND))),
          lambda r: str(_seq(r).index(r.target) + 1), _read("target"), needs=("copy_spaced",)),
    _kind("count_symbol", "L0", "bare", lambda rng, i: _target(rng, i, FIND),
          lambda r: str(_seq(r).count(r.target)), _read("target"),
          needs=("copy_spaced", "count_up")),
    _kind("insert_at", "L0", "list",
          lambda rng, i: (lambda s: {"seq": s, "n": rng.randint(1, len(s) + 1),
                                     "ins": str(rng.randint(0, 9))})(digits(rng, tier(i, EDIT))),
          lambda r: _insert_at(_seq(r), r.n, r.ins), _read("n", "ins"),
          needs=("copy_spaced", "nth_symbol", "count_up")),
    _kind("insert_at_indexed", "L0", "list",
          lambda rng, i: (lambda s: {"seq": s, "n": rng.randint(1, len(s) + 1),
                                     "ins": str(rng.randint(0, 9))})(digits(rng, tier(i, EDIT))),
          lambda r: _insert_at(_seq(r), r.n, r.ins), _read_indexed("n", "ins"), show=_indexed,
          needs=("insert_at", "nth_indexed")),
    _kind("delete_at", "L0", "list",
          lambda rng, i: (lambda s: {"seq": s, "n": rng.randint(1, len(s))})(digits(rng, tier(i, EDIT))),
          lambda r: " ".join(_seq(r)[:r.n - 1] + _seq(r)[r.n:]), _read("n"), needs=("nth_symbol",)),
    _kind("replace_at", "L0", "list", lambda rng, i: _differs(rng, i, swap=False),
          _replaced, _read("n", "ins"), needs=("nth_symbol", "copy_spaced")),
    _kind("swap_at", "L0", "list", lambda rng, i: _differs(rng, i, swap=True),
          _swapped, _read("n"), needs=("nth_symbol", "copy_spaced")),
    _kind("cyclic_next", "L1", "continue", _cyclic,
          lambda r: _seq(r)[len(r.seq) % _period(_seq(r))], _read_seq,
          needs=("nth_symbol", "count_up")),
    _kind("insert_between_all", "L1", "list",
          lambda rng, i: {"seq": digits(rng, tier(i, SHORT)), "ins": str(rng.randint(0, 9))},
          _between, _read("ins"), needs=("insert_at", "copy_spaced")),
    _kind("insert_after_target", "L1", "list",
          lambda rng, i: {**_target(rng, i), "ins": str(rng.randint(0, 9))},
          lambda r: " ".join(_after(_seq(r), r.target, r.ins)), _read("target", "ins"),
          needs=("insert_at", "find_symbol")),
    _kind("insert_after_marked", "L1", "steps",
          lambda rng, i: {**_target(rng, i, (5, 8, 12, 16)), "ins": str(rng.randint(0, 9))},
          _marked, _read("target", "ins"), needs=("insert_after_target", "find_symbol"),
          steps=True),
    _kind("delete_all_target", "L1", "list", _delete_all,
          lambda r: " ".join(x for x in _seq(r) if x != r.target), _read("target"),
          needs=("delete_at", "count_symbol")),
    _kind("sort_seq", "L2", "list", _sort, lambda r: spaced(sorted(r.seq), ", "), _read_seq,
          show=lambda r: spaced(r.seq, ", "), needs=("compare_vals",)),
]
