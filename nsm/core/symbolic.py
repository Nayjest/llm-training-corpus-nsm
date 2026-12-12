"""Symbolic records: short dialogues about symbols as written — copy
and edit a sequence, work a calculation out in steps, convert between
bases, track brackets.

    > Repeat the digits exactly: 4 0 9 2.
    < 4 0 9 2.
    > Subtract step by step, tens then units: 58-24.
    < 58-24=50-20=30 ; 8-4=4 ; 58-24=34.
    > Write 13 in binary by repeated halving, showing each remainder.
    < 13 r1 ; 6 r0 ; 3 r1 ; 1 r1 ; = 1 1 0 1.

Adopted from the symbolic_foundations experiment's learnability
screen (see experiments/ in the experiment branch): the families
kept here are the ones a small model could learn from these
exercises alone, or whose decomposed (step-by-step) form could —
direct-answer siblings that neither worked (`add_small`, `mul_large`,
`hex_enc`) stay out, as do families the corpus already tells in
words (`add_ones`, powers of small bases in `numbers`, progressions
in `sequence`). Categories by complexity, the order `made` emits:

- `sequences` (L0–L1): copy digits in several formats, mirror,
  reverse, count, continue, find/nth, insert, duplicate, insert
  between every pair.
- `calc` (L2): column addition and subtraction, division with its
  quotient/remainder trace, multiplication as repeated addition,
  binary by halving, powers by repeated multiplication — canonical
  decomposed formats: one fixed step skeleton, numbers change.
- `numbers` (L2–L3): read binary back, powers of two, primality,
  greatest common divisor, the UTF-8 bytes of a character.
- `brackets` (L1–L2): nesting depth, balanced or not, completing an
  expression's brackets, the one flipped bracket's place.

The grammar's `symbolic` section says it: `asks` (frames by intent,
each with `{data}`) and `clauses` (per kind, the explanatory wording
that prints the canonical data — digits, an expression, `n=`/`target=`/
`ins=`/`value=`/`char=` notation identical in every language).
`nsm.validate` reads every question back (`read_question`) and works
the answer out again. Records are `>`/`<` dialogues like every type;
`nsm.chat` renders them as chat messages unchanged.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass

from nsm.core.realize import Language, capitalized

# kind -> (category, level, intent)
KINDS = {
    "copy_digits": ("sequences", "L0", "repeat"),
    "copy_newline": ("sequences", "L0", "repeat"),
    "copy_arrow": ("sequences", "L0", "repeat"),
    "mirror_digits": ("sequences", "L0", "repeat"),
    "reverse_seq": ("sequences", "L0", "reverse"),
    "count_up": ("sequences", "L0", "list"),
    "continue_count": ("sequences", "L0", "continue"),
    "duplicate_each": ("sequences", "L0", "list"),
    "nth_symbol": ("sequences", "L1", "bare"),
    "find_symbol": ("sequences", "L1", "bare"),
    "insert_at": ("sequences", "L1", "list"),
    "insert_between_all": ("sequences", "L1", "list"),
    "add_column": ("calc", "L2", "compute"),
    "sub_column": ("calc", "L2", "compute"),
    "div_steps": ("calc", "L2", "compute"),
    "mul_as_add": ("calc", "L2", "compute"),
    "binary_trace": ("calc", "L2", "list"),
    "powers_trace": ("calc", "L2", "compute"),
    "binary_dec": ("numbers", "L2", "list"),
    "powers_two": ("numbers", "L2", "compute"),
    "bytes_of_char": ("numbers", "L2", "list"),
    "is_prime": ("numbers", "L3", "judge"),
    "gcd_small": ("numbers", "L3", "compute"),
    "paren_depth": ("brackets", "L1", "compute"),
    "paren_expr_balance": ("brackets", "L1", "judge"),
    "paren_complete": ("brackets", "L2", "list"),
    "paren_fix_position": ("brackets", "L2", "compute"),
}
PER_KIND = 40
JUDGE = frozenset({"is_prime", "paren_expr_balance"})


@dataclass(frozen=True, slots=True)
class Record:
    kind: str
    seq: tuple = ()          # digits (symbols) as written
    expr: str = ""           # canonical expression, as written
    n: int = 0               # position asked about, from 1
    target: str = ""         # the digit found/counted
    ins: str = ""            # the digit inserted/substituted
    value: int = 0           # the number asked about
    char: str = ""           # the character whose bytes are asked
    sep: str = " "           # count_up: the separator as written
    variant: int = 0         # clause/frame variant, same in every language

    @property
    def category(self) -> str:
        return KINDS[self.kind][0]

    @property
    def level(self) -> str:
        return KINDS[self.kind][1]


def _digits(rng: random.Random, n: int) -> tuple:
    return tuple(rng.randint(0, 9) for _ in range(n))


def _tier(i: int, sizes: tuple) -> int:
    return sizes[i % len(sizes)]


def _build(kind: str, rng: random.Random, i: int) -> Record:
    v = i          # clause/frame variant index; render takes it modulo each list's length
    if kind == "copy_digits":
        return Record(kind, seq=_digits(rng, _tier(i, (4, 8, 12, 16))), variant=v)
    if kind == "copy_newline":
        return Record(kind, seq=_digits(rng, _tier(i, (4, 8, 12, 16))), variant=v)
    if kind == "copy_arrow":
        return Record(kind, seq=_digits(rng, _tier(i, (4, 8, 12, 16))), variant=v)
    if kind == "mirror_digits":
        return Record(kind, seq=_digits(rng, _tier(i, (2, 3, 4, 6))), variant=v)
    if kind == "reverse_seq":
        return Record(kind, seq=_digits(rng, _tier(i, (3, 5, 8, 12))), variant=v)
    if kind == "count_up":
        return Record(kind, n=_tier(i, (5, 12, 20, 30)),
                      sep=rng.choice((" ", ", ", "\n")), variant=v)
    if kind == "continue_count":
        start = rng.randint(0, 20)
        seq = tuple(range(start, start + _tier(i, (3, 5, 8, 12))))
        return Record(kind, seq=seq, variant=v)
    if kind == "duplicate_each":
        return Record(kind, seq=_digits(rng, _tier(i, (3, 5, 8, 12))), variant=v)
    if kind == "nth_symbol":
        seq = _digits(rng, _tier(i, (5, 10, 16, 24)))
        return Record(kind, seq=seq, n=rng.randint(1, len(seq)), variant=v)
    if kind == "find_symbol":
        seq = _digits(rng, _tier(i, (5, 10, 16, 24)))
        at = rng.randrange(len(seq))
        return Record(kind, seq=seq, target=str(seq[at]), variant=v)
    if kind == "insert_at":
        seq = _digits(rng, _tier(i, (4, 6, 10, 14)))
        return Record(kind, seq=seq, n=rng.randint(1, len(seq) + 1),
                      ins=str(rng.randint(0, 9)), variant=v)
    if kind == "insert_between_all":
        return Record(kind, seq=_digits(rng, _tier(i, (3, 5, 8, 12))),
                      ins=str(rng.randint(0, 9)), variant=v)
    if kind == "add_column":
        a, b = rng.randint(11, 99), rng.randint(11, 99)
        return Record(kind, expr=f"{a}+{b}", variant=v)
    if kind == "sub_column":
        while True:
            a, b = rng.randint(21, 99), rng.randint(11, 99)
            if a >= b and a % 10 >= b % 10 and a // 10 >= b // 10:
                break
        return Record(kind, expr=f"{a}-{b}", variant=v)
    if kind == "div_steps":
        b = rng.randint(2, 9)
        a = b * rng.randint(3, 15) + rng.randint(0, b - 1)
        return Record(kind, expr=f"{a}//{b}", variant=v)
    if kind == "mul_as_add":
        return Record(kind, expr=f"{rng.randint(2, 9)}*{rng.randint(2, 9)}", variant=v)
    if kind == "binary_trace":
        return Record(kind, value=rng.randint(2, _tier(i, (31, 63, 127, 255))), variant=v)
    if kind == "powers_trace":
        a = rng.randint(2, 9)
        return Record(kind, expr=f"{a}^{rng.randint(2, 4)}", variant=v)
    if kind == "binary_dec":
        n = rng.randint(2, _tier(i, (31, 63, 127, 255)))
        return Record(kind, seq=tuple(int(c) for c in format(n, "b")), variant=v)
    if kind == "powers_two":
        return Record(kind, expr=f"2^{_tier(i, (4, 6, 8, 10, 12))}", variant=v)
    if kind == "bytes_of_char":
        return Record(kind, char=rng.choice("aAzZ09éüñçßабвгдєжз漢あ"), variant=v)
    if kind == "is_prime":
        return Record(kind, value=rng.randint(2, _tier(i, (50, 100, 200, 500))), variant=v)
    if kind == "gcd_small":
        return Record(kind, expr=f"gcd({rng.randint(2, 200)},{rng.randint(2, 200)})", variant=v)
    if kind == "paren_depth":
        seq, depth = [], 0
        for _ in range(_tier(i, (6, 10, 14, 20))):
            if depth == 0 or rng.random() < 0.5:
                seq.append("(")
                depth += 1
            else:
                seq.append(")")
                depth -= 1
        return Record(kind, expr="".join(seq), variant=v)
    if kind == "paren_expr_balance":
        expr = _balanced_expr(rng)
        if rng.random() < 0.5:
            expr = _unbalance(rng, expr)
        return Record(kind, expr=expr, variant=v)
    if kind == "paren_complete":
        toks = _balanced_tokens(rng)
        cuts, depth = [], 0
        for k, t in enumerate(toks[:-1], 1):
            depth += t == "("
            depth -= t == ")"
            if depth > 0 and (toks[k - 1].isdigit() or toks[k - 1] == ")"):
                cuts.append((k, depth))
        k, _d = rng.choice(cuts)
        return Record(kind, expr="".join(toks[:k]), variant=v)
    if kind == "paren_fix_position":
        while True:
            seq = list(_dyck(rng, rng.randint(3, 6)))
            at = rng.randrange(len(seq))
            flipped = seq[:]
            flipped[at] = ")" if flipped[at] == "(" else "("
            fixes = [j for j in range(len(seq))
                     if _balanced("".join(flipped[:j]
                                          + [")" if flipped[j] == "(" else "("]
                                          + flipped[j + 1:]))]
            if fixes == [at]:
                return Record(kind, expr="".join(flipped), variant=v)
    raise KeyError(kind)


def _balanced_tokens(rng: random.Random) -> list[str]:
    a, b, c = (str(rng.randint(1, 20)) for _ in range(3))
    return rng.choice((
        ["(", a, "+", b, ")", "*", c],
        [a, "*", "(", b, "+", c, ")"],
        ["(", "(", a, "+", b, ")", "-", c, ")"],
        [a, "+", "(", b, "-", c, ")"],
    ))


def _balanced_expr(rng: random.Random) -> str:
    return "".join(_balanced_tokens(rng))


def _unbalance(rng: random.Random, expr: str) -> str:
    spots = [i for i, ch in enumerate(expr) if ch in "()"]
    at = rng.choice(spots)
    return expr[:at] + expr[at + 1:]


def _dyck(rng: random.Random, pairs: int) -> str:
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


def _balanced(expr: str) -> bool:
    depth = 0
    for ch in expr:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _is_prime(n: int) -> bool:
    return n >= 2 and all(n % p for p in range(2, math.isqrt(n) + 1))


def _binary_trace(n: int) -> str:
    steps, x = [], n
    while x > 0:
        steps.append(f"{x} r{x % 2}")
        x //= 2
    return " ; ".join(steps) + f" ; = {' '.join(format(n, 'b'))}"


def _powers_trace(a: int, b: int) -> str:
    steps, v = [], a
    for _ in range(b - 1):
        steps.append(f"{v}*{a}={v * a}")
        v *= a
    return " ; ".join(steps)


def seq_text(r: Record) -> str:
    """The sequence as the clause prints it, in the kind's format."""
    if r.kind == "copy_newline":
        return "\n".join(map(str, r.seq))
    if r.kind == "copy_arrow":
        return " -> ".join(map(str, r.seq))
    if r.kind == "count_up":
        return r.sep.join(str(x) for x in range(1, r.n + 1))
    return " ".join(map(str, r.seq))


def compute(r: Record):
    """The answer the payload gives: a string, or a bool for judge kinds."""
    k, seq = r.kind, [str(x) for x in r.seq]
    if k in ("copy_digits", "copy_newline", "copy_arrow"):
        return seq_text(r)
    if k == "mirror_digits":
        return " ".join([*seq, *reversed(seq)])
    if k == "reverse_seq":
        return " ".join(reversed(seq))
    if k == "count_up":
        return seq_text(r)
    if k == "continue_count":
        return str(int(seq[-1]) + 1)
    if k == "duplicate_each":
        return " ".join(x for x in seq for _ in (0, 1))
    if k == "nth_symbol":
        return seq[r.n - 1]
    if k == "find_symbol":
        return str(seq.index(r.target) + 1)
    if k == "insert_at":
        return " ".join([*seq[:r.n - 1], r.ins, *seq[r.n - 1:]])
    if k == "insert_between_all":
        out = [seq[0]]
        for x in seq[1:]:
            out += [r.ins, x]
        return " ".join(out)
    if k == "add_column":
        a, b = (int(x) for x in r.expr.split("+"))
        return (f"{a}+{b}={a // 10 * 10}+{b // 10 * 10}={a // 10 * 10 + b // 10 * 10} ; "
                f"{a % 10}+{b % 10}={a % 10 + b % 10} ; {a}+{b}={a + b}")
    if k == "sub_column":
        a, b = (int(x) for x in r.expr.split("-"))
        return (f"{a}-{b}={a // 10 * 10}-{b // 10 * 10}={a // 10 * 10 - b // 10 * 10} ; "
                f"{a % 10}-{b % 10}={a % 10 - b % 10} ; {a}-{b}={a - b}")
    if k == "div_steps":
        a, b = (int(x) for x in r.expr.split("//"))
        q, rem = divmod(a, b)
        return f"{b}*{q}={b * q} ; {a}-{b * q}={rem} ; {a}//{b}={q} r{rem}"
    if k == "mul_as_add":
        a, b = (int(x) for x in r.expr.split("*"))
        return "+".join([str(b)] * a)
    if k == "binary_trace":
        return _binary_trace(r.value)
    if k == "powers_trace":
        a, b = (int(x) for x in r.expr.split("^"))
        return _powers_trace(a, b)
    if k == "binary_dec":
        n = 0
        for x in seq:
            n = 2 * n + int(x)
        return str(n)
    if k == "powers_two":
        return str(2 ** int(r.expr.split("^")[1]))
    if k == "bytes_of_char":
        return " ".join(map(str, r.char.encode("utf-8")))
    if k == "is_prime":
        return _is_prime(r.value)
    if k == "gcd_small":
        a, b = (int(x) for x in r.expr[r.expr.index("(") + 1:-1].split(","))
        return str(math.gcd(a, b))
    if k == "paren_depth":
        depth = top = 0
        for ch in r.expr:
            depth += ch == "("
            depth -= ch == ")"
            top = max(top, depth)
        return str(top)
    if k == "paren_expr_balance":
        return _balanced(r.expr)
    if k == "paren_complete":
        return r.expr + ")" * (r.expr.count("(") - r.expr.count(")"))
    if k == "paren_fix_position":
        fixes = [j for j in range(len(r.expr))
                 if _balanced(r.expr[:j] + ("(" if r.expr[j] == ")" else ")")
                              + r.expr[j + 1:])]
        return str(fixes[0] + 1) if len(fixes) == 1 else ""
    raise KeyError(k)


def fields_of(r: Record) -> dict:
    """The slots the clause templates print."""
    return {"seq": seq_text(r), "expr": r.expr, "value": str(r.value),
            "n": str(r.n), "target": r.target, "ins": r.ins, "char": r.char,
            "sep": {", ": ",", "\n": "newline"}.get(r.sep, "space")}


def render(lang: Language, r: Record) -> str:
    """One task as a short dialogue: the question, then the answer."""
    said = lang.symbolic
    _cat, _lvl, intent = KINDS[r.kind]
    clauses = said["clauses"][r.kind]
    clause = clauses[r.variant % len(clauses)].format(**fields_of(r))
    frames = said["asks"][intent]
    question = capitalized(lang.fill(frames[r.variant % len(frames)].format(data=clause)))
    answer = compute(r)
    if isinstance(answer, bool):
        answer = lang.answers["yes" if answer else "no"].rstrip(".")
    return f"> {question}\n< {capitalized(answer)}."


def made() -> list[Record]:
    """Every kind's records, the same payloads in every language."""
    return [_build(kind, random.Random(f"symbolic:{kind}:{i}"), i)
            for kind in KINDS for i in range(PER_KIND)]


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made()]


# --- reading a question back (for nsm.validate) ---------------------------

_RUN = re.compile(r"(?<![\w])\d+(?:(?:,\s+|\s)\d+)+(?![\w])")


def _seq_in(text: str) -> tuple:
    """The longest digit run in a question, as written symbols."""
    best = ()
    for m in _RUN.finditer(text):
        toks = tuple(t for t in re.split(r"[,\s]+", m.group(0).strip(" ,\n")) if t)
        if len(toks) > len(best):
            best = toks
    return best


def _expr_in(text: str) -> str:
    cands = re.findall(r"[0-9(][0-9()+\-*/^]*", text)
    cands = [c for c in cands if any(ch.isdigit() for ch in c)]
    return max(cands, key=len) if cands else ""


def read_question(kind: str, question: str) -> Record | None:
    """The record a question asks about, read back from its text."""
    line = question.replace(" -> ", " ") if kind == "copy_arrow" else question
    nm = re.search(r"n=(\d+)", line)
    im = re.search(r"ins=(\d)", line)
    tm = re.search(r"target=([^\s?.,;:)]+)", line)
    vm = re.search(r"value=(\d+)", line)
    base = {"kind": kind, "variant": 0}
    if kind in ("copy_digits", "copy_newline", "copy_arrow", "mirror_digits",
                "reverse_seq", "continue_count", "duplicate_each", "binary_dec"):
        seq = _seq_in(line)
        return Record(seq=tuple(int(x) for x in seq), **base) if seq else None
    if kind == "count_up":
        sm = re.search(r"\bsep=(,|space|newline)", line)
        if not nm:
            return None
        sep = {",": ", ", "newline": "\n"}.get(sm.group(1) if sm else "", " ")
        return Record(n=int(nm.group(1)), sep=sep, **base)
    if kind == "nth_symbol":
        seq = _seq_in(line)
        return Record(seq=tuple(map(int, seq)), n=int(nm.group(1)), **base) if seq and nm else None
    if kind == "find_symbol":
        seq = _seq_in(line)
        return Record(seq=tuple(map(int, seq)), target=tm.group(1), **base) if seq and tm else None
    if kind == "insert_at":
        seq = _seq_in(line)
        ok = seq and nm and im
        return Record(seq=tuple(map(int, seq)), n=int(nm.group(1)), ins=im.group(1),
                      **base) if ok else None
    if kind == "insert_between_all":
        seq = _seq_in(line)
        return Record(seq=tuple(map(int, seq)), ins=im.group(1), **base) if seq and im else None
    if kind in ("add_column", "sub_column", "div_steps", "mul_as_add",
                "powers_trace", "powers_two", "paren_complete", "paren_expr_balance"):
        expr = _expr_in(line)
        return Record(expr=expr, **base) if expr else None
    if kind == "gcd_small":
        m = re.search(r"gcd\((\d+),(\d+)\)", line)
        return Record(expr=f"gcd({m.group(1)},{m.group(2)})", **base) if m else None
    if kind == "binary_trace":
        return Record(value=int(vm.group(1)), **base) if vm else None
    if kind == "is_prime":
        return Record(value=int(vm.group(1)), **base) if vm else None
    if kind == "bytes_of_char":
        m = re.search(r"char=(\S)", line, re.UNICODE)
        return Record(char=m.group(1), **base) if m else None
    if kind in ("paren_depth", "paren_fix_position"):
        m = re.search(r"[()]{3,}", line)
        return Record(expr=m.group(0), **base) if m else None
    return None
