"""Facts and the rules that join them.

A fact is a triple (relation, a, b): ("capital", "kyiv", "ukraine") says
that Kyiv is the capital of Ukraine. A relation named "not R" says that
R does not hold. A domain keeps the facts of the world and its rules in
`nsm/core/facts/<domain>.yaml`. A rule takes one of four forms:

- inverse: R(a, b) gives S(b, a). A relation that is its own inverse is
  symmetric.
- transitive: R(a, b) and R(b, c) give R(a, c), never R(a, a).
- compose: R(a, b) and S(b, c) give T(a, c).
- exclude: an asymmetric R(a, b) gives not R(b, a), and of two
  opposite values v and w, R(a, v) gives not R(a, w).

`closure` applies the rules until nothing new follows. `holds` reads a
fact from the closure as True, False, or None where the facts decide
neither.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

from nsm.core import yamlio

FOLDER = Path(__file__).parent / "facts"

Fact = tuple[str, object, object]


@dataclass(frozen=True, eq=False)
class Rules:
    inverse: dict[str, str]
    transitive: frozenset[str]
    compose: tuple[tuple[str, str, str], ...]
    asymmetric: frozenset[str]
    opposite: dict[str, dict[str, str]]      # relation → value → the opposite value


@cache
def domain(name: str) -> dict:
    """A domain's file: its tables of the world and its `rules`."""
    return yamlio.loads((FOLDER / f"{name}.yaml").read_text(encoding="utf-8"))[0]


@cache
def rules(name: str) -> Rules:
    given = domain(name).get("rules", {})
    opposite: dict[str, dict[str, str]] = {}
    for relation, pairs in given.get("opposite", {}).items():
        for v, w in pairs:
            opposite.setdefault(relation, {}).update({v: w, w: v})
    return Rules(inverse=dict(given.get("inverse", {})),
                 transitive=frozenset(given.get("transitive", ())),
                 compose=tuple(tuple(c) for c in given.get("compose", ())),
                 asymmetric=frozenset(given.get("asymmetric", ())),
                 opposite=opposite)


def closure(facts, rules: Rules) -> frozenset[Fact]:
    """The facts and everything the rules derive from them."""
    known = set(facts)
    while True:
        after: dict[tuple, set] = {}
        for r, a, b in known:
            after.setdefault((r, a), set()).add(b)
        more = set()
        for r, a, b in known:
            if r in rules.inverse:
                more.add((rules.inverse[r], b, a))
            if r in rules.asymmetric:
                more.add((f"not {r}", b, a))
            if b in rules.opposite.get(r, {}):
                more.add((f"not {r}", a, rules.opposite[r][b]))
            if r in rules.transitive:
                more |= {(r, a, c) for c in after.get((r, b), ()) if c != a}
        for r, s, t in rules.compose:
            more |= {(t, a, c) for r2, a, b in known if r2 == r for c in after.get((s, b), ())}
        if more <= known:
            return frozenset(known)
        known |= more


def holds(known: frozenset[Fact], r: str, a, b) -> bool | None:
    if (r, a, b) in known:
        return True
    if (f"not {r}", a, b) in known:
        return False
    return None


def values(known: frozenset[Fact], r: str, a) -> list:
    """Every b with R(a, b)."""
    return sorted(b for r2, a2, b in known if r2 == r and a2 == a)


def subjects(known: frozenset[Fact], r: str, b) -> list:
    """Every a with R(a, b)."""
    return sorted(a for r2, a, b2 in known if r2 == r and b2 == b)


def one(found: list):
    """The only value found, or None."""
    return found[0] if len(found) == 1 else None


def contradictions(known: frozenset[Fact]) -> list[Fact]:
    """The facts whose negation is known too."""
    return sorted(f for f in known if (f"not {f[0]}", f[1], f[2]) in known)
