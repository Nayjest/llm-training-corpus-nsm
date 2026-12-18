"""Brackets: balanced or not, how deep, which one is flipped, how an
expression closes, and an expression worked out from its innermost
brackets.

    > Answer yes or no: Are the brackets in (()))( balanced?
    < No.
    > Show the steps: (3+4)*(5+6), innermost brackets first.
    < 3+4=7 ; 5+6=11 ; 7*11=77 ; (3+4)*(5+6)=77.
"""

from __future__ import annotations

import random
import re

from nsm.core.symbolic.base import Kind, Record, balanced, dyck, expr_in, expr_trace, tier


def _brackets(least: int):
    def back(q: str) -> dict | None:
        m = re.search(rf"[()]{{{least},}}", q)
        return {"expr": m.group(0)} if m else None
    return back


def _expr(q: str) -> dict | None:
    found = expr_in(q)
    return {"expr": found} if found else None


def _depth_build(rng: random.Random, i: int) -> dict:
    seq, depth = [], 0
    for _ in range(tier(i, (6, 10, 14, 20))):
        if depth == 0 or rng.random() < 0.5:
            seq.append("(")
            depth += 1
        else:
            seq.append(")")
            depth -= 1
    return {"expr": "".join(seq)}


def _depth(r: Record) -> str:
    depth = top = 0
    for ch in r.expr:
        depth += ch == "("
        depth -= ch == ")"
        top = max(top, depth)
    return str(top)


def _balance_build(rng: random.Random, i: int) -> dict:
    """Balanced half the time, by construction; else a string of the
    same length that is not."""
    pairs = tier(i, (1, 2, 3, 4, 5))
    if rng.random() < 0.5:
        return {"expr": dyck(rng, pairs)}
    while True:
        expr = "".join(rng.choice("()") for _ in range(2 * pairs))
        if not balanced(expr):
            return {"expr": expr}


def _tokens(rng: random.Random) -> list[str]:
    a, b, c = (str(rng.randint(1, 20)) for _ in range(3))
    return rng.choice((
        ["(", a, "+", b, ")", "*", c],
        [a, "*", "(", b, "+", c, ")"],
        ["(", "(", a, "+", b, ")", "-", c, ")"],
        [a, "+", "(", b, "-", c, ")"],
    ))


def _expr_balance(rng: random.Random, i: int) -> dict:
    expr = "".join(_tokens(rng))
    if rng.random() < 0.5:
        spots = [j for j, ch in enumerate(expr) if ch in "()"]
        at = rng.choice(spots)
        expr = expr[:at] + expr[at + 1:]
    return {"expr": expr}


def _complete_build(rng: random.Random, i: int) -> dict:
    toks = _tokens(rng)
    cuts, depth = [], 0
    for k, t in enumerate(toks[:-1], 1):
        depth += t == "("
        depth -= t == ")"
        if depth > 0 and (toks[k - 1].isdigit() or toks[k - 1] == ")"):
            cuts.append((k, depth))
    k, _depth = rng.choice(cuts)
    return {"expr": "".join(toks[:k])}


def _flip(s: str, j: int) -> str:
    return s[:j] + ("(" if s[j] == ")" else ")") + s[j + 1:]


def _fix_build(rng: random.Random, i: int) -> dict:
    while True:
        seq = list(dyck(rng, rng.randint(3, 6)))
        at = rng.randrange(len(seq))
        flipped = "".join(seq[:at] + [")" if seq[at] == "(" else "("] + seq[at + 1:])
        if [j for j in range(len(seq)) if balanced(_flip(flipped, j))] == [at]:
            return {"expr": flipped}


def _fix(r: Record) -> str:
    fixes = [j for j in range(len(r.expr)) if balanced(_flip(r.expr, j))]
    return str(fixes[0] + 1) if len(fixes) == 1 else ""


def _eval_build(rng: random.Random, i: int) -> dict:
    """One pair of brackets, every step at zero or above."""
    a, b, c = (rng.randint(1, 20) for _ in range(3))
    if rng.random() < 0.5:
        op = rng.choice("+-")
        a, b = (max(a, b), min(a, b)) if op == "-" else (a, b)
        return {"expr": f"({a}{op}{b})+{c}"}
    op = rng.choice("+-")
    if op == "-" and a < b + c:
        a += b + c
    return {"expr": f"{a}{op}({b}+{c})"}


def _nested_build(rng: random.Random, i: int) -> dict:
    a, b, c, d = (rng.randint(1, 20) for _ in range(4))
    form = rng.randrange(3)
    if form == 0:
        return {"expr": f"({a}+{b})*({c}+{d})"}
    if form == 1:
        b, c = max(b, c), min(b, c)
        return {"expr": f"{a}*({b}-{c})+{d}"}
    d = min(d, (a + b) * c)
    return {"expr": f"(({a}+{b})*{c})-{d}"}


def _kind(name, level, intent, build, answer, read, **more) -> Kind:
    return Kind(name, "brackets", level, intent, build, answer, read, **more)


KINDS = [
    _kind("paren_balance", "L1", "judge", _balance_build, lambda r: balanced(r.expr), _brackets(2),
          needs=("copy_comma",)),
    _kind("paren_depth", "L1", "compute", _depth_build, _depth, _brackets(3),
          needs=("paren_balance",)),
    _kind("paren_eval", "L1", "steps", _eval_build, lambda r: expr_trace(r.expr), _expr,
          needs=("mixed_addsub", "mul_table", "paren_depth"), steps=True),
    _kind("paren_expr_balance", "L1", "judge", _expr_balance, lambda r: balanced(r.expr), _expr,
          needs=("paren_balance", "paren_depth")),
    _kind("paren_complete", "L1", "list", _complete_build,
          lambda r: r.expr + ")" * (r.expr.count("(") - r.expr.count(")")), _expr,
          needs=("paren_depth",)),
    _kind("paren_fix_position", "L2", "compute", _fix_build, _fix, _brackets(3),
          needs=("paren_depth", "paren_complete")),
    _kind("paren_expr", "L3", "steps", _nested_build, lambda r: expr_trace(r.expr), _expr,
          needs=("paren_eval", "precedence_expr", "paren_complete"), steps=True),
]
