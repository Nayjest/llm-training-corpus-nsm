"""Fresh records of the four families, drawn as the release draws them but
from other seeds, so that no model has read them.

`fresh(family, salt, count)` draws `count` records of each kind the way
the module's `made()` does, with `salt` in every seed, and drops any
record whose text the release holds (`release_texts`).
"""

from __future__ import annotations

import random
from collections import Counter
from functools import cache
from pathlib import Path

from nsm.core import logic, mind, people, relation

REPO = Path(__file__).resolve().parents[2]
PEOPLE_KINDS = ("person", "place", "boss", "couple")


def _relation(salt: str, count: int):
    out = []
    for kind, draw in (("born", relation._born), ("kin", relation._kin),
                       ("born_short", relation._born_short), ("kin_short", relation._kin_short)):
        given = {n: Counter() for n in (*relation.BORN_ASKS, "ends", "kin_ask", "kin_yesno")}
        out += [relation._worded(draw(random.Random(f"relation:{kind}:{salt}:{i}"), given),
                                 f"{kind}:{salt}:{i}") for i in range(count)]
    return out


def _logic(salt: str, count: int):
    out = []
    for kind in logic.KINDS:
        given = {True: Counter(), False: Counter()}
        for i in range(count):
            r = logic._draw(random.Random(f"logic:{kind}:{salt}:{i}"), kind, given)
            out.append(logic._worded(r, f"{salt}:{kind}:{i}"))
    return out


def _mind(salt: str, count: int):
    out = []
    for kind in ("moved",):                 # the box (`contents`) is left out
        given = {n: Counter() for n in ("look", "knows", "thinks", "surprise")}
        planned = 0
        for i in range(count):
            planned += i // 4 % 2 == 0
            wanted = sum(given["surprise"].values()) < planned
            out.append(mind._draw(random.Random(f"mind:{kind}:{salt}:{i}"), kind, given,
                                  ("sincere", "", "lie", "")[i % 4], wanted))
    return out


def _people(salt: str, count: int):
    out = []
    draws = {"person": people._person, "place": people._place, "boss": people._boss,
             "couple": people._couple}
    for kind in PEOPLE_KINDS:
        given: dict[str, Counter] = {k: Counter() for k in
                                     (*people.ENDS, *people.PAIRS, *people.WHEN, *people.WORKED,
                                      "talk", "who", "tie", "same", "where", "wins", "bigger",
                                      "earlier", "town", "start", "existed", "is_above",
                                      "same_boss", "man_older", "named", "first", "child", "said",
                                      "event", "two", "trait", "like", "is_trait")}
        seen: set = set()
        out += [draws[kind](random.Random(f"people:{kind}:{salt}:{i}"), i, given, seen)
                for i in range(count)]
    return out


DRAWS = {"relation": _relation, "logic": _logic, "mind": _mind, "people": _people}
MODULES = {"relation": relation, "logic": logic, "mind": mind, "people": people}


@cache
def release_texts(lang: str) -> frozenset[str]:
    """Every record text of the release in a language, any split."""
    text = (REPO / "datasets" / lang / "records.yaml").read_text(encoding="utf-8")
    out, cur, inside = set(), [], False
    for line in text.splitlines():
        if line.startswith("- type:"):
            if cur:
                out.add("\n".join(cur))
            cur, inside = [], False
        elif line.startswith("  text: |"):
            inside = True
        elif inside and line.startswith("    "):
            cur.append(line[4:])
    if cur:
        out.add("\n".join(cur))
    return frozenset(out)


def fresh(family: str, salt: str, count: int, lang) -> list[tuple[object, str]]:
    """(record, text) pairs of a family no release holds, in a language."""
    mod, held = MODULES[family], release_texts(lang.code)
    out = []
    for r in DRAWS[family](salt, count):
        t = mod.render(lang, r)
        if t not in held:
            out.append((r, t))
    return out
