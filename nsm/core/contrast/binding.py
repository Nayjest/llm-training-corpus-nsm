"""Two participants, six ways to ask which role each one plays."""
from dataclasses import replace
from functools import cache
from itertools import combinations, product
import random

from nsm.chat import messages_of, system_lines_for
from nsm.core.corpus import Item
from nsm.core.dialogue import reserved
from . import Batch, Pair, eligible
from .read import validate
from .surface import CODES, Case, Surface, words
from .world import Family, Trace, f

# Each bit changes one fact or one aspect of its presentation.
AXES = {
    "bind-position": ("order", "aside"),
    "bind-gift": ("giver", "mention"),
    "bind-race": ("arrival", "mention"),
    "bind-scale": ("larger", "mention"),
    "bind-lines": ("morning", "evening", "line-order"),
    "bind-alias": ("chair", "alias", "wording", "code-order"),
}
TASKS = tuple(AXES)
# Keep the two cross-line tasks at 256 chats each and spend most of the
# remaining 512 on relations that can be expressed in either direction.
FAMILIES = {"bind-position": 8, "bind-gift": 18, "bind-race": 18,
            "bind-scale": 20, "bind-lines": 4, "bind-alias": 8}
IDS = {
    "bind-position": ("read", "number"), "bind-gift": ("give", "book"),
    "bind-race": ("before", "after"), "bind-scale": ("number", "more", "less"),
    "bind-lines": ("read", "number"), "bind-alias": ("name", "write"),
}


@cache
def cast():
    # Keep translations aligned even when different names are reserved.
    return sorted(set.intersection(*(set(eligible(code)) for code in CODES)))


def split(task, a, b):
    if task not in TASKS or a not in cast() or b not in cast() or a >= b:
        raise ValueError("invalid binding family")
    # Share ownership even between tasks. Changing an alias or the wording
    # never moves this pair of people out of its split.
    return Family(("binding", a, b), {}, ()).split


def quota(task):
    return FAMILIES[task]


def trace(task, first, second, alternate=0, reverse=0):
    a, b = "BA" if first else "AB"
    if task == "bind-position":
        facts = [f("roster", a, b)]
        if second:
            facts.append(f("aside"))
        answers = {f("rank", p): i for i, p in enumerate((a, b), 1)}
    elif task == "bind-lines":
        c, d = "BA" if second else "AB"
        facts = [f("morning", a, b), f("evening", c, d)]
        answers = {f("shift", p, i): rank for i, row in enumerate(facts)
                   for rank, p in enumerate(row.args, 1)}
        if alternate:
            facts.reverse()
        answers.update({f("row_rank", p, i): rank for i, row in enumerate(facts)
                        for rank, p in enumerate(row.args, 1)})
    elif task == "bind-alias":
        labels = "BA" if second else "AB"
        facts = [f("reversed" if reverse else "aliases", *labels),
                 f("minutes" if alternate else "meeting", a, b)]
        answers = {f("chair"): labels.index(a), f("scribe"): labels.index(b)}
    else:
        direct, inverse = {"bind-gift": ("gives", "gets"), "bind-race": ("ahead", "behind"),
                           "bind-scale": ("double", "half")}[task]
        facts = [f(inverse, b, a) if second else f(direct, a, b)]
        if task == "bind-gift":
            answers = {f("giver"): a, f("recipient"): b}
        elif task == "bind-race":
            answers = {f("earlier_runner"): a, f("later_runner"): b}
        else:
            counts = {a: 2, b: 1}
            answers = {f("operation", p): "÷2" if counts[p] == 2 else "×2" for p in "AB"}
    return Trace(tuple(facts), (), (), answers)


def family(task, a, b):
    members, edges = {}, []
    axes = AXES[task]
    for bits in product("01", repeat=len(axes)):
        member = "".join(bits)
        members[member] = trace(task, *map(int, bits))
        for i, axis in enumerate(axes):
            if bits[i] == "0":
                edges.append((member, member[:i]+"1"+member[i+1:], axis))
        # A consistent renaming exchanges both the codebook and the roles.
        # In the other three tasks hold mention order fixed and invert the relation.
        if bits[0] == "0" and task in ("bind-alias", "bind-gift", "bind-race", "bind-scale"):
            axis = "rename" if task == "bind-alias" else "relation"
            edges.append((member, "1"+str(1-int(bits[1]))+member[2:], axis))
    return Family((task, a, b), members, tuple(edges))


def row_questions(view, person, index):
    name = view.person(person)["name"]
    return [view.lang.fill(text.format(a=name))
            for text in words(view.code)[("bind_row1", "bind_row2")[index]]]


class BindingBatch(Batch):
    def controls(self):
        if self.family.key[0] != "bind-lines":
            return
        # A wording control tests row selection only when the two orders disagree.
        view = Surface(self.cases[0].code, self.family.id, cast=self.family.key[1:])
        for case in self.cases:
            query, = case.queries
            if query.kind != "row_rank":
                continue
            first, second = self.family.members[case.member].facts
            if first.args == second.args:
                continue
            (question, answer), = case.turns
            other, = [q for q in row_questions(view, *query.args) if q != question]
            alt = replace(case, turns=((other, answer),))
            validate(case.code, alt.messages)
            yield Pair("row-wording", case, alt)


def render(code, group, seed, ordinal=False):
    task, a, b = group.key
    view = Surface(code, (seed, group.id), cast=(a, b))
    cases = []
    for member, state in group.members.items():
        story = "\n".join(view.say("bind_"+fact.kind, *fact.args) for fact in state.facts)
        for q, value in state.answers.items():
            if q.kind == "shift":
                p, i = q.args
                question = view.say(("bind_am", "bind_pm")[i], p)
            elif q.kind == "row_rank":
                question = row_questions(view, *q.args)[ordinal]
            else:
                question = view.say("bind_"+q.kind, *q.args)
            if task == "bind-alias":
                answer = words(code).get("bind_codes", "AB")[value] + "."
            else:
                answer = view.answer(q, value)
            case = Case(code, group.id, group.split, task, member, story, group.key,
                        frozenset(IDS[task]), (q,), ((question, answer),))
            if messages_of(case.text, system_lines_for(code)) != case.messages:
                raise ValueError("lossy binding chat")
            validate(code, case.messages)
            cases.append(case)
    if reserved(code).shows(Item("instruction", text="\n".join(c.text for c in cases))):
        raise ValueError(f"{code}: release probe in binding family")
    return BindingBatch(group, tuple(cases))


@cache
def pairs(part):
    return tuple((a, b) for a, b in combinations(cast(), 2) if split(TASKS[0], a, b) == part)


def batches(code, task, seed, part="train"):
    """Different pairs per draw, with one complete grid per pair."""
    if task not in TASKS or part not in ("train", "valid", "probe"):
        raise ValueError((task, part))
    rng = random.Random(f"binding-v1:{task}:{seed}")
    start = rng.randrange(2)
    for i, (a, b) in enumerate(rng.sample(pairs(part), quota(task))):
        yield render(code, family(task, a, b), seed, ordinal=bool((start+i) % 2))
