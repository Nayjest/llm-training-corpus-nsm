"""Intervene on one role or fact. Ask a sensitive and a stable question on both sides.

The four single-turn chats are inseparable. Each question must be answerable
on its own, without the other version, the control answer, tags or a seed.
"""
from collections import Counter
from dataclasses import replace
from functools import lru_cache
import random

from nsm import transfer_release
from nsm.chat import messages_of, system_lines_for
from nsm.core import contrast, mind
from nsm.core.contrast import binding, read, world
from nsm.core.contrast.surface import Surface
from nsm.core.contrast.world import Family
from nsm.core.corpus import Item
from nsm.core.dialogue import reserved


QUOTAS = {"train": 28, "valid": 2, "probe": 2}
# Each name selects a change to the world, not a way of phrasing a question.
TRANSFERS = {"giver": "reverse", "opening-stock": "given", "refund": "returned", "execution": "planned"}
BELIEFS = {"witness": "witness", "first-return": "return_order", "report": "report", "location": "destination"}
NATIVE = {
    "wiring": ("circuit", "wiring"), "operator": ("circuit", None),
    "rule-sign": ("logic", "rule"), "premise-owner": ("logic", None),
    "prior-winner": ("dependency", "source"), "current-player": ("dependency", "role"),
    "push": ("domino", "push"),
}
# The second independent fact about the same people supplies the control.
# A shift list already gives both people two independent ranks.
BINDINGS = {
    "book-giver": ("bind-gift", "giver", "bind-race"),
    "finish-order": ("bind-race", "arrival", "bind-gift"),
    "larger-stock": ("bind-scale", "larger", "bind-position"),
    "list-order": ("bind-position", "order", "bind-scale"),
    "shift-order": ("bind-lines", "morning", None),
    "chair": ("bind-alias", "chair", "bind-position"),
    "code-owner": ("bind-alias", "alias", "bind-position"),
}
MECHANISMS = (*TRANSFERS, "entry", "stay", "start-square", "jump", *NATIVE, *BELIEFS, *BINDINGS)
# Prefer the consequence of a change over copying an altered premise.
FOCUS = {
    **{m: ("now",) for m in TRANSFERS},
    "entry": ("departure",), "stay": ("first_out", "last_out"),
    "start-square": ("position",), "jump": ("left", "right"),
    "wiring": ("effect", "without"), "operator": ("cause",),
    "prior-winner": ("winner",), "current-player": ("winner",),
    "push": ("falls", "last"), "shift-order": ("shift",),
}


def _visit(rng, mechanism):
    """Exchange arrival times or lengths of stay while holding the other factor fixed."""
    x = rng.randrange(8 * 60, 18 * 60)
    y = x + rng.randint(5, 15)
    a, b = rng.randint(20, 40), rng.randint(60, 90)
    if rng.randrange(2):
        x, y = y, x
    if rng.randrange(2):
        a, b = b, a

    def stay(start, other, duration, second):
        end, fixed = start + duration, other + second
        # Place the actual departure on the matching side of the native
        # short/long grid. Both visits end after both people have arrived.
        early = min(end, fixed - 3)
        late = max(end, fixed + 3)
        family = world.visit(start, other, early, late, fixed, early + 1)
        return family, family.members["short" if end < fixed else "long"]

    first, left = stay(x, y, a, b)
    other, right = stay(y, x, a, b) if mechanism == "entry" else stay(x, y, b, a)
    return first, left, other, right


def _worlds(rng, mechanism):
    """Return two native traces and their canonical families before drawing words."""
    if mechanism in TRANSFERS:
        # Disjoint from the smaller dialogue transfer quantities.
        x, y = rng.sample(range(55, 80), 2)
        args = (rng.randint(12, 54), rng.randint(1, 11), rng.randrange(2))
        first = world.transfer(x, y, *args)
        other = world.transfer(y, x, *args) if mechanism == "opening-stock" else first
        before = "done" if mechanism == "execution" else "given"
        return first, first.members[before], other, other.members[TRANSFERS[mechanism]]
    if mechanism in ("entry", "stay"):
        return _visit(rng, mechanism)
    if mechanism in ("start-square", "jump"):
        x = rng.randrange(85, 165)
        y = x + rng.choice((-1, 1)) * rng.randint(20, 28)
        args = (rng.randint(45, 50), rng.choice((-1, 1)) * rng.randint(5, 10), rng.randint(5, 8))
        first = world.space(x, y, *args)
        other = world.space(y, x, *args) if mechanism == "start-square" else first
        move = rng.choice(("west", "east"))
        second = move if mechanism == "start-square" else ("east" if move == "west" else "west")
        return first, first.members[move], other, other.members[second]
    if mechanism in BELIEFS:
        axis = BELIEFS[mechanism]
        n = rng.randint(2, 4)
        actors = [rng.randrange(3)]
        for _ in range(n - 1):
            actors.append((actors[-1] + rng.randint(1, 2)) % 3)
        group = world.belief(rng.sample(mind.PLACES, n + 2), actors, n,
                             report=axis == "report", return_order=axis == "return_order")
    else:
        domain, axis = NATIVE[mechanism]
        group = contrast.draw(domain, rng)
        if group is None:
            return None
    if axis is None:
        # A cast exchange reassigns the two button presses or the two
        # premises. Keep objective lamp times or the shared conclusion.
        name = rng.choice(("nn", "yy") if mechanism == "premise-owner" else ("direct", "cross"))
        a = b = name
    else:
        a, b, _ = rng.choice([e for e in group.edges if e[2] == axis])
    return group, group.members[a], group, group.members[b]


def _native(code, mechanism, pair, rng):
    first, left, other, right = pair
    if first.key != other.key:
        raise ValueError(f"{mechanism} crossed a native family")
    seed = rng.getrandbits(64)
    cast = rng.sample(binding.cast(), 3)
    for i, trace in enumerate((left, right)):
        if i and mechanism in ("operator", "premise-owner"):
            cast = [cast[1], cast[0], cast[2]]
        view = Surface(code, seed, cast=cast)
        group = replace(first, members={"single": trace}, edges=())
        yield [case for case in view.cases(group) if len(case.turns) == 1]


def _bound(code, mechanism, pair, rng):
    task, axis, control = BINDINGS[mechanism]
    primary = binding.family(task, *pair)
    if task == "bind-lines":
        axis = rng.choice(("morning", "evening"))
    a, b, _ = rng.choice([edge for edge in primary.edges if edge[2] == axis])

    def questions(group, keys):
        states = {k: group.members[k] for k in keys}
        batch = binding.render(code, replace(group, members=states, edges=()), rng.getrandbits(64))
        return [[c for c in batch.cases if c.member == key and c.queries[0].kind != "row_rank"]
                for key in keys]

    sides = questions(primary, (a, b))
    if not control:
        yield from sides
        return
    secondary = binding.family(control, *pair)
    if secondary.split != primary.split:
        raise ValueError("two tasks have different owners for the same people")
    fixed, = questions(secondary, (rng.choice(list(secondary.members)),))
    reverse = rng.randrange(2)
    for cases in sides:
        parts = (fixed, cases) if reverse else (cases, fixed)
        story = "\n".join(f"{i}. {part[0].story}" for i, part in enumerate(parts, 1))
        ids = cases[0].story_ids | fixed[0].story_ids
        yield [replace(c, story=story, story_ids=ids) for c in cases + fixed]


def _answer(code, story, question):
    # Numbered binding statements have disjoint query types. Exactly one
    # statement must support the question. A group must exercise both.
    if story.startswith("1. "):
        first, second = story[3:].split("\n2. ")
        answers = []
        for i, part in enumerate((first, second)):
            try:
                answers.append((read.solve(code, part, question), i))
            except ValueError:
                pass
        if len(answers) != 1:
            raise ValueError("ambiguous or unsupported role question")
        return answers[0]
    return read.solve(code, story, question), None


def validate(code, item):
    """Re-answer from the printed story alone, without metadata or sibling records."""
    messages = messages_of(item.text, system_lines_for(code))
    if item.type != "roles" or len(messages) != 2 or [m["role"] for m in messages] != ["user", "assistant"]:
        raise ValueError("expected one role question")
    story, question = messages[0]["content"].rsplit("\n", 1)
    answer, source = _answer(code, story, question)
    if messages[1]["content"] != answer:
        raise ValueError(f"incorrect role answer: {item.text}")
    return story, question, answer, source


def validate_group(code, items):
    rows = {}
    for item in items:
        story, question, answer, source = validate(code, item)
        queries = rows.setdefault(story, {})
        if question in queries:
            raise ValueError("duplicate role question")
        queries[question] = answer, source
    if len(rows) != 2 or any(len(row) != 2 for row in rows.values()):
        raise ValueError("incomplete role group")
    left, right = rows.values()
    if left.keys() != right.keys() or sum(left[q][0] != right[q][0] for q in left) != 1:
        raise ValueError("expected matched questions with one changed answer")
    for row in rows.values():
        if {index for _, index in row.values()} not in ({None}, {0, 1}):
            raise ValueError("missing a binding statement")


def _grid(code, mechanism, key, sides, rng):
    left, right = ({case.turns[0][0]: case for case in cases} for cases in sides)
    stable, changed = [], []
    for q, case in left.items():
        if q not in right:
            continue
        if case.turns == right[q].turns:
            stable.append(q)
        elif mechanism not in FOCUS or case.queries[0].kind in FOCUS[mechanism]:
            changed.append(q)
    if not changed or not stable:
        raise ValueError(f"{key}: no matched intervention and control")
    questions = rng.choice(changed), rng.choice(stable)
    cases = [row[q] for row in (left, right) for q in questions]
    rng.shuffle(cases)
    tag = frozenset({f"roles:{mechanism}"})
    items = [Item("roles", layer=c.topics[1], text=c.text, tags=tag, draw=f"{key}:{i}")
             for i, c in enumerate(cases)]
    if any(reserved(code).shows(item) for item in items):
        return None
    validate_group(code, items)
    return items


@lru_cache(maxsize=12)
def _prior(code, seed):
    """Exclude the native families already sampled for the static contrast and dialogue sets."""
    return frozenset(key.rsplit(":", 1)[1] for _, key, _ in transfer_release.groups(code, seed))


def groups(code, seed):
    used = set(_prior(code, 0) | _prior(code, seed))
    texts = set()
    for mechanism in MECHANISMS:
        rng = random.Random(f"roles-v1:{seed}:{mechanism}")
        counts = Counter()
        for _ in range(4096):
            if mechanism in BINDINGS:
                part = next(p for p, n in QUOTAS.items() if counts[p] < n)
                pair = rng.choice(binding.pairs(part))
                if any(Family((task, *pair), {}, ()).id in used for task in binding.TASKS):
                    continue
                family = Family(("binding", *pair), {}, ())
                sides = _bound(code, mechanism, pair, rng)
            else:
                pair = _worlds(rng, mechanism)
                if not pair:
                    continue
                family = pair[0]
                sides = _native(code, mechanism, pair, rng)
            owner = family.split
            if counts[owner] >= QUOTAS[owner] or family.id in used:
                continue
            key = f"roles:{mechanism}:{family.id}"
            items = _grid(code, mechanism, key, sides, rng)
            if not items or not texts.isdisjoint(item.text for item in items):
                continue
            texts.update(item.text for item in items)
            used.add(family.id)
            counts[owner] += 1
            yield owner, key, items
            if counts == QUOTAS:
                break
        else:
            raise ValueError(f"insufficient role groups for {code}/{mechanism}: {counts}")
