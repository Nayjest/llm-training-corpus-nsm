"""How many steps a text question needs, from the record's world state.

A step is one fact or one operation the answer needs beyond reading a
sentence of the text: a told fact joined to another, a premise applied,
a move the asked person did not see, one addition. `steps(family, r, q)`
gives the number, or None where the question is not a chain (a «we don't
know», a whole-group question, a question of surprise).

The families (record types of `nsm.core`):

- relation: births and kin; the length of the shortest path between the
  two people in the graph of told facts (every asked pair is at least two
  facts apart).
- logic: of a person, the premises applied from what is told of them
  (all, none: one; chain: one or two).
- people: boss (who manages whom through others), place (who lives where
  as whom), couple and person (years added or taken away).
- mind: where a thing is (1), where one will look (1 if they saw the last
  move, 2 if not), whether one knows (look + 1), where one thinks another
  will look (3).
"""

from __future__ import annotations

from collections import deque

from nsm.core import logic, mind, people, relation

FAMILIES = ("relation", "logic", "people", "mind")
MODULES = {"relation": relation, "logic": logic, "people": people, "mind": mind}


def _path(edges, a: int, b: int) -> list[int] | None:
    """The people from a to b along told facts, both ends included."""
    nxt: dict[int, list[int]] = {}
    for x, y in edges:
        nxt.setdefault(x, []).append(y)
        nxt.setdefault(y, []).append(x)
    back, todo = {a: None}, deque([a])
    while todo:
        x = todo.popleft()
        if x == b:
            out = []
            while x is not None:
                out.append(x)
                x = back[x]
            return out[::-1]
        for y in sorted(nxt.get(x, ())):
            if y not in back:
                back[y] = x
                todo.append(y)
    return None


def relation_path(r, q) -> list[int] | None:
    if q.kind not in ("earlier", "was_before", "kin_ask", "kin_yesno"):
        return None
    if relation.answer(r, q) is None:
        return None
    return _path([(f.a, f.b) for f in r.facts], q.a, q.b)


def logic_chain(r, q) -> list[tuple[str, bool]] | None:
    """The literals from a told fact of the person to the answer, each
    following from the one before by a premise (contrapositives too)."""
    if q.who < 0:
        return None
    value = logic.answer(r, q)
    if value is None:
        return None
    rules: dict[tuple[str, bool], list[tuple[str, bool]]] = {}
    for s in r.premises:
        if s.form == "all":
            rules.setdefault((s.p, True), []).append((s.q, True))
            rules.setdefault((s.q, False), []).append((s.p, False))
        elif s.form == "none":
            rules.setdefault((s.p, True), []).append((s.q, False))
            rules.setdefault((s.q, True), []).append((s.p, False))
    goal = (q.pred, value)
    starts = [(f.pred, f.yes) for f in r.facts if f.who == q.who]
    back = {s: None for s in starts}
    todo = deque(starts)
    while todo:
        x = todo.popleft()
        if x == goal:
            out = []
            while x is not None:
                out.append(x)
                x = back[x]
            return out[::-1]
        for y in rules.get(x, ()):
            if y not in back:
                back[y] = x
                todo.append(y)
    return None


def mind_steps(r, q) -> int | None:
    if q.kind in mind.SURPRISE:
        return None
    actual, belief, _ = mind.minds(r)
    if q.kind in ("where", "real"):
        return 1
    look = 1 if belief[q.a] == actual else 2
    if q.kind == "look":
        return look
    if q.kind == "knows":
        return look + 1
    return 3                                           # thinks


def people_steps(r, q) -> int | None:
    k = q.kind
    if r.kind == "boss":
        if k == "above":
            return len(people.above(r, q.a))
        if k == "is_above":
            up = people.above(r, q.b)
            return up.index(q.a) + 1 if q.a in up else None
        if k in ("boss", "manages", "same_boss"):
            return 1
        return None
    if r.kind == "place":
        if people.known(r, q.a, q.b, q.what) is None:
            return None
        path = _path([(t.a, t.b) for t in r.ties], q.a, q.b)
        return len(path) - 1 if path else None
    if r.kind == "couple":
        c = r.couple
        if k == "age_child":
            return 2 if c.chain else 1
        if k == "span":
            return 1 if c.chain else None
        if k == "between":
            return None if c.chain else 1
        if k in ("age_wed", "older"):
            return 1
        return None
    if r.kind == "person" and k in ("older", "born", "later", "ago"):
        return 1
    return None


def steps(family: str, r, q) -> int | None:
    if family == "relation":
        path = relation_path(r, q)
        return len(path) - 1 if path else None
    if family == "logic":
        chain = logic_chain(r, q)
        return len(chain) - 1 if chain else None
    if family == "mind":
        return mind_steps(r, q)
    return people_steps(r, q)
