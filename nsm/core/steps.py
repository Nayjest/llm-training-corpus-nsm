"""Steps records: a job, the steps it takes, which must come first, and
the tool each step takes.

    Кожну справу можна починати лише тоді, коли зроблено все, що треба зробити перед нею.
    Щоб посадити дерево, треба полити саджанець, викопати яму, засипати яму землею й поставити саджанець у яму (не обов'язково в такому порядку).
    Перш ніж полити саджанець, треба поставити саджанець у яму. Перш ніж засипати яму землею, треба поставити саджанець у яму. Перш ніж поставити саджанець у яму, треба її викопати.
    > З чого можна почати?
    < Викопати яму.
    > Що треба зробити, перш ніж засипати яму землею?
    < Викопати яму й поставити саджанець у яму.
    > Чи можна спершу засипати яму землею, а потім полити саджанець?
    < Так.

Planning: what a job takes and in what order. Eight everyday jobs, each
four to six steps: soup, a birdhouse, a tree planted, breakfast, a
letter sent, a shelf put up, a present wrapped, pancakes. A step needs
another done first where it cannot be done before it (the water is
boiled after it is poured, the boards are nailed after they are sawed)
or where cooks and carpenters always do it so; two steps that need
nothing of each other come in either order. The kinds:

- `plan`: a rule (a step starts once everything it needs is done), the
  steps in a drawn order and what each needs first; then what one can
  start with or, some steps done, what one can do now; everything that
  must be done before a step, the steps it needs and the steps they
  need; and whether one step can come first and another after it.
- `tools`: someone wants a job done and has the tools it takes and one
  or two more, from another kind of work; which tool a step takes, what
  a tool is for, whether a tool will be needed. The tool a step takes is
  what everyone takes for it: a knife cuts the bread, a spade digs.
- `team`: two share a job, each does their steps one after another in
  the order said, and each step takes so many minutes; both start at
  once, and a step waits until the steps it needs are done, whoever
  does them. Then in how many minutes all is done, whether one of them
  will have to wait, who finishes their part first or how long one
  would take alone.
- `check`: two were to do a job, each their part, and a third checks
  the work at the end: what was done, in the job's order, then who did
  nothing and that the rest was not done, then the check. Then
  what is left to do, whether one did all of their part, who was to do
  a step that is left.

How long a step takes is drawn within what it takes in life: boiling
the water five to ten minutes, a stamp a minute or two. Minutes are
written in digits, the word in the form the number's plural category
asks (`history.plural`).

A plan lists the steps in a drawn order and says so; what someone has
done, who does which step, and every list in an answer follow the job's
own order, one the steps can be done in: «або» where any one of them will do (what one
can start with), «і» where all of them must be done (what comes
before).

The grammar's `steps` section says it: `rule`, `goal`, `needs` and the
questions; `wants` and `has` for the tools; `each`, `team`, `part`,
`lasts` and `minutes` (by case and plural category) for a team;
`shared`, `was_to`, `checked`, `did`, `none` and `rest` for a check;
a template by the gender of the one it names (`m`, `f`; for two, `f`
only where both are women) where the language says it so; `tasks`,
each with its `goal` and its `steps` (`do`: what to do, «помити
овочі»; `done`: what someone has done, by gender where the language
has it); `tools`, each in the forms `tool_forms` names for a list of what someone has, for an
answer and for a question, `number: pl` where a verb agrees with a
plural («ножиці знадобляться»).
"""

from __future__ import annotations

import functools
import itertools
import random
from collections import Counter
from dataclasses import dataclass, replace

from nsm.core.history import plural
from nsm.core.mind import person
from nsm.core.realize import Language

KINDS = ("plan", "tools", "team", "check")
RECORDS = 60              # records of each kind
PEOPLE = 50               # names a record draws from (names.yaml, by index)


@dataclass(frozen=True, slots=True)
class Step:
    id: str
    needs: tuple[str, ...] = ()   # what must be done first
    tool: str = ""                # what everyone takes for it
    minutes: tuple[int, int] = (1, 2)   # how long it takes: at least, at most


# each job in an order its steps can be done in
TASKS: dict[str, tuple[Step, ...]] = {
    "soup": (Step("wash", minutes=(2, 4)), Step("pour", minutes=(1, 2)),
             Step("cut", ("wash",), "knife", (4, 8)), Step("boil", ("pour",), minutes=(5, 10)),
             Step("add", ("cut", "boil"), minutes=(1, 2)), Step("stir", ("add",), "spoon", (1, 3))),
    "birdhouse": (Step("mark", (), "pencil", (3, 6)), Step("saw", ("mark",), "saw", (6, 12)),
                  Step("nail", ("saw",), "hammer", (6, 10)),
                  Step("paint", ("nail",), "brush", (8, 15)),
                  Step("hang", ("nail",), "ladder", (2, 5))),
    "tree": (Step("dig", (), "shovel", (8, 15)), Step("set", ("dig",), minutes=(1, 3)),
             Step("fill", ("set",), "shovel", (3, 6)), Step("water", ("set",), "can", (1, 3))),
    "breakfast": (Step("slice", (), "knife", (1, 3)), Step("butter", ("slice",), "knife", (1, 3)),
                  Step("cheese", (), "knife", (1, 3)), Step("top", ("butter", "cheese")),
                  Step("boil", (), "kettle", (3, 5)), Step("brew", ("boil",), minutes=(2, 4))),
    "letter": (Step("write", (), "pen", (8, 15)), Step("fold", ("write",)),
               Step("address", (), "pen", (2, 4)), Step("stamp"),
               Step("post", ("fold", "address", "stamp"), minutes=(3, 8))),
    "shelf": (Step("saw", (), "saw", (4, 8)), Step("drill", (), "drill", (4, 8)),
              Step("screw", ("saw", "drill"), "screwdriver", (5, 10)),
              Step("books", ("screw",), minutes=(2, 5))),
    "gift": (Step("paper", (), "scissors", (1, 3)), Step("wrap", ("paper",), minutes=(3, 6)),
             Step("ribbon", (), "scissors"), Step("tie", ("wrap", "ribbon"), minutes=(1, 3)),
             Step("card", (), "pen", (2, 5))),
    "pancakes": (Step("eggs"), Step("mix", ("eggs",), "whisk", (3, 6)),
                 Step("heat", minutes=(2, 4)), Step("pour", ("mix", "heat")),
                 Step("flip", ("pour",), "spatula", (1, 3))),
}
# the kind of work a tool is for; a record's other tools come from another kind
TOOLS = {"knife": "kitchen", "spoon": "kitchen", "kettle": "kitchen", "whisk": "kitchen",
         "spatula": "kitchen", "saw": "workshop", "hammer": "workshop", "brush": "workshop",
         "ladder": "workshop", "drill": "workshop", "screwdriver": "workshop",
         "shovel": "garden", "can": "garden", "pencil": "desk", "pen": "desk", "scissors": "desk"}
LIKE = {"knife": "scissors", "scissors": "knife"}   # one can do the other's job


@dataclass(frozen=True, slots=True)
class Question:
    kind: str                     # plan: start, now, before, either; tools: which, purpose,
                                  # need; team: end, wait, first, alone; check: left, did, whose
    a: str = ""                   # a step; purpose, need: a tool
    b: str = ""                   # either: the step after
    done: tuple[str, ...] = ()    # now: the steps done, in the job's own order
    who: int = -1                 # wait, alone, did: which of the two (0 or 1)


@dataclass(frozen=True, slots=True)
class Record:
    kind: str
    task: str
    order: tuple[str, ...]        # the steps in the order the text says them
    person: int = -1              # tools, and who asks what to do now
    tools: tuple[str, ...] = ()   # tools: what the person has, in the order said
    questions: tuple[Question, ...] = ()
    people: tuple[int, ...] = ()  # team, check: the two who share the job; check: then who checks it
    part: tuple[int, ...] = ()    # team, check: which of the two does each step, in the job's order
    minutes: tuple[int, ...] = () # team: how long each step takes, in the job's order
    done: tuple[str, ...] = ()    # check: the steps done, in the job's order

    @property
    def gender(self) -> str:
        return gender(self.person)


def gender(i: int) -> str:
    """Names alternate by gender: even a man's, odd a woman's."""
    return "m" if i % 2 == 0 else "f"


# --- what a job needs ------------------------------------------------------------

def steps(task: str) -> dict[str, Step]:
    return {s.id: s for s in TASKS[task]}


@functools.cache
def first(task: str, step: str) -> frozenset[str]:
    """Every step that must be done before this one: the steps it needs,
    and the steps those need."""
    out: set[str] = set()
    for need in steps(task)[step].needs:
        out |= {need} | first(task, need)
    return frozenset(out)


def tools_of(task: str) -> list[str]:
    """The tools a job takes, each once, in the order of its steps."""
    return list(dict.fromkeys(s.tool for s in TASKS[task] if s.tool))


def free(task: str, done) -> list[str]:
    """The steps not done whose needs all are."""
    return [s.id for s in TASKS[task] if s.id not in done and set(s.needs) <= set(done)]


def timed(r: Record) -> dict[str, tuple[int, int]]:
    """When each step starts and ends, in minutes from the start: each
    of the two does their steps one after another in the job's order, a
    step once they are free and the steps it needs are done."""
    at: dict[str, tuple[int, int]] = {}
    free_at = [0, 0]
    for s, who, took in zip(TASKS[r.task], r.part, r.minutes):
        start = max([free_at[who]] + [at[n][1] for n in s.needs])
        at[s.id] = (start, start + took)
        free_at[who] = start + took
    return at


def waits(r: Record, who: int) -> bool:
    """Whether one of the two stands idle before a step of theirs: the
    steps it needs are not done yet when they are free."""
    at, end = timed(r), 0
    for s, p in zip(TASKS[r.task], r.part):
        if p == who:
            if at[s.id][0] > end:
                return True
            end = at[s.id][1]
    return False


def finished(r: Record, who: int) -> int:
    """The minute one of the two is done with their part."""
    at = timed(r)
    return max(at[s.id][1] for s, p in zip(TASKS[r.task], r.part) if p == who)


def answer(r: Record, q: Question):
    """A list of steps in the job's own order, True or False, a tool, a
    number of minutes, or which of the two (0 or 1)."""
    task = TASKS[r.task]
    if q.kind == "end":
        return max(end for _, end in timed(r).values())
    if q.kind == "wait":
        return waits(r, q.who)
    if q.kind == "first":
        return min((0, 1), key=lambda who: finished(r, who))
    if q.kind == "alone":
        return sum(r.minutes)
    if q.kind == "left":
        return [s.id for s in task if s.id not in r.done]
    if q.kind == "did":
        return all(s.id in r.done for s, p in zip(task, r.part) if p == q.who)
    if q.kind == "whose":
        return r.part[[s.id for s in task].index(q.a)]
    if q.kind == "start":
        return [s.id for s in task if not s.needs]
    if q.kind == "now":
        return free(r.task, q.done)
    if q.kind == "before":
        return [s.id for s in task if s.id in first(r.task, q.a)]
    if q.kind == "either":
        return q.b not in first(r.task, q.a)
    if q.kind == "which":
        return steps(r.task)[q.a].tool
    if q.kind == "purpose":
        return [s.id for s in task if s.tool == q.a]
    return q.a in tools_of(r.task)


# --- drawing a record -------------------------------------------------------------

def _least(rng: random.Random, sides: dict, given: Counter):
    """Of the sides a question can take here, one given least so far,
    and one of those on it."""
    least = min(given[s] for s in sides if sides[s])
    side = rng.choice(sorted((s for s in sides if sides[s] and given[s] == least), key=str))
    given[side] += 1
    return side, rng.choice(sides[side])


def _either(rng: random.Random, task: str, given: Counter) -> Question:
    """Whether one step can come first and another after it: no where the
    other must be done before it, yes where neither needs the other."""
    ids = [s.id for s in TASKS[task]]
    pairs = list(itertools.permutations(ids, 2))
    sides = {False: [(a, b) for a, b in pairs if b in first(task, a)],
             True: [(a, b) for a, b in pairs if b not in first(task, a) and a not in first(task, b)]}
    _, (a, b) = _least(rng, sides, given)
    return Question("either", a, b)


def _plan(rng: random.Random, i: int, given: Counter, seen: set) -> Record:
    task = list(TASKS)[i % len(TASKS)]
    while True:
        order = [s.id for s in TASKS[task]]
        rng.shuffle(order)
        if tuple(order) not in seen:
            break
    seen.add(tuple(order))
    if i % 2 == 0:
        opening = Question("start")
    else:
        done: list[str] = []
        for _ in range(rng.randint(1, len(order) - 2)):
            done.append(rng.choice(free(task, done)))
        opening = Question("now", done=tuple(s.id for s in TASKS[task] if s.id in done))
    deep = [s for s in order if len(first(task, s)) >= 2]
    asked = (opening, Question("before", rng.choice(deep)), _either(rng, task, given))
    return Record("plan", task, tuple(order), rng.randrange(PEOPLE), questions=asked)


def _tools(rng: random.Random, i: int, given: Counter, seen: set) -> Record:
    task = list(TASKS)[i % len(TASKS)]
    used = tools_of(task)
    kinds = {TOOLS[t] for t in used}
    others = [t for t in TOOLS if TOOLS[t] not in kinds and not {LIKE.get(t)} & set(used)]
    while True:
        who = rng.randrange(PEOPLE)
        has = used + rng.sample(others, rng.randint(1, 2))
        rng.shuffle(has)
        if (who, task) not in seen:
            break
    seen.add((who, task))
    which = rng.choice([s.id for s in TASKS[task] if s.tool])
    purpose = rng.choice([t for t in used if t != steps(task)[which].tool] or used)
    _, need = _least(rng, {True: [t for t in used if t != purpose] or used,
                           False: [t for t in has if t not in used]}, given)
    asked = (Question("which", which), Question("purpose", purpose), Question("need", need))
    return Record("tools", task, tuple(s.id for s in TASKS[task]), who, tuple(has), asked)


def _shared(rng: random.Random, task: str) -> tuple[int, ...]:
    """Which of the two does each step; each does at least one."""
    n = len(TASKS[task])
    while True:
        part = tuple(rng.randrange(2) for _ in range(n))
        if 0 < sum(part) < n:
            return part


def _side(i: int) -> bool:
    """Yes and no in turn, each job both ways: the jobs go in turn too."""
    return (i // len(TASKS) + i) % 2 == 0


def _team(rng: random.Random, i: int, given: Counter, seen: set) -> Record:
    task = list(TASKS)[i % len(TASKS)]
    ids = tuple(s.id for s in TASKS[task])
    while True:
        people = tuple(rng.sample(range(PEOPLE), 2))
        part = _shared(rng, task)
        minutes = tuple(rng.randint(*s.minutes) for s in TASKS[task])
        r = Record("team", task, ids, people=people, part=part, minutes=minutes)
        asked = [who for who in (0, 1) if waits(r, who) == _side(i)]
        if asked and finished(r, 0) != finished(r, 1) and (task, part, minutes) not in seen:
            break
    seen.add((task, part, minutes))
    last = Question("first") if i // len(TASKS) % 2 == 0 else Question("alone", who=rng.randrange(2))
    return replace(r, questions=(Question("end"), Question("wait", who=rng.choice(asked)), last))


def _check(rng: random.Random, i: int, given: Counter, seen: set) -> Record:
    task = list(TASKS)[i % len(TASKS)]
    ids = tuple(s.id for s in TASKS[task])
    while True:
        people = tuple(rng.sample(range(PEOPLE), 3))
        part = _shared(rng, task)
        done: list[str] = []
        for _ in range(rng.randint(1, len(ids) - 1)):
            done.append(rng.choice(free(task, done)))
        r = Record("check", task, ids, people=people, part=part,
                   done=tuple(s for s in ids if s in done))
        asked = [who for who in (0, 1) if answer(r, Question("did", who=who)) == _side(i)]
        if asked and (task, part, r.done) not in seen:
            break
    seen.add((task, part, r.done))
    left = answer(r, Question("left"))
    return replace(r, questions=(Question("left"), Question("did", who=rng.choice(asked)),
                                 Question("whose", rng.choice(left))))


@functools.cache
def made() -> tuple[Record, ...]:
    """RECORDS of each kind, no job said twice in one order, no one
    wanting one job twice, no job shared or checked twice the same way;
    yes and no come in turn."""
    draw = {"plan": _plan, "tools": _tools, "team": _team, "check": _check}
    out = []
    for kind in KINDS:
        given, seen = Counter(), set()
        out += [draw[kind](random.Random(f"steps:{kind}:{i}"), i, given, seen)
                for i in range(RECORDS)]
    return tuple(out)


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made()]


# --- the text ---------------------------------------------------------------

def capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def listed(lang: Language, items: list[str], word: str = "and") -> str:
    """«a, b і c»; `word` is the grammar's `and` or `or`."""
    if len(items) == 1:
        return items[0]
    return f"{', '.join(items[:-1])} {lang.steps[word]} {items[-1]}"


def do(lang: Language, task: str, step: str) -> str:
    return lang.steps["tasks"][task]["steps"][step]["do"]


def done(lang: Language, task: str, step: str, gender: str) -> str:
    said = lang.steps["tasks"][task]["steps"][step]["done"]
    return said if isinstance(said, str) else said[gender]


def tool(lang: Language, name: str, use: str) -> str:
    """A tool in the form the grammar's `tool_forms` gives for `use`: has,
    answer or ask."""
    return lang.steps["tools"][name][lang.steps["tool_forms"][use]]


def numbered(lang: Language, key: str, name: str) -> str:
    """A template by the number of the tool it asks of."""
    frame = lang.steps[key]
    return frame if isinstance(frame, str) else frame[lang.steps["tools"][name].get("number", "sg")]


def goal(lang: Language, r: Record) -> str:
    g = lang.steps
    return lang.fill(g["goal"].format(goal=g["tasks"][r.task]["goal"],
                                      list=listed(lang, [do(lang, r.task, s) for s in r.order])))


def needs(lang: Language, r: Record) -> str:
    """What each step needs, in the order the steps are said."""
    task = steps(r.task)
    said = []
    for s in r.order:
        before = [n for n in r.order if n in task[s].needs]
        if before:
            told = ([again(lang, r.task, before[0], s)] if len(before) == 1
                    else [do(lang, r.task, n) for n in before])
            said.append(lang.steps["needs"].format(step=do(lang, r.task, s),
                                                   list=listed(lang, told)))
    return lang.fill(" ".join(said))


def again(lang: Language, task: str, step: str, then: str) -> str:
    """A step said right after the one that needs it: its thing, named
    there already, as a pronoun where the grammar gives the form (`it`):
    «Перш ніж порізати овочі, треба їх помити», not «…помити овочі»."""
    said = lang.steps["tasks"][task]["steps"][step]
    thing = said["do"].split(" ", 1)[-1]
    return said.get("it", said["do"]) if thing in do(lang, task, then) else said["do"]


def wants(lang: Language, r: Record) -> str:
    g = lang.steps
    return lang.fill(g["wants"].format(a=person(lang, r.person), goal=g["tasks"][r.task]["goal"],
                                       list=listed(lang, [do(lang, r.task, s) for s in r.order])))


def has(lang: Language, r: Record) -> str:
    return lang.fill(lang.steps["has"].format(a=person(lang, r.person), list=listed(
        lang, [tool(lang, t, "has") for t in r.tools])))


def framed(lang: Language, key: str, g: str) -> str:
    """A template, or the one for the gender where it has one."""
    frame = lang.steps[key]
    return frame if isinstance(frame, str) else frame[g]


def pair(r: Record) -> str:
    """The gender two people take together: `f` only where both are women."""
    return "f" if all(gender(p) == "f" for p in r.people[:2]) else "m"


def took(lang: Language, n: int, case: str) -> str:
    """«3 хвилини», «21 хвилину»: so many minutes, the word in the case
    and the number's plural category."""
    return f"{n} {lang.steps['minutes'][case][plural(lang.code, n)]}"


def parts(lang: Language, r: Record) -> str:
    """Who does which steps, in the job's order: how long each takes for
    a team, what each was to do for a check."""
    out = []
    for who, p in enumerate(r.people[:2]):
        items = [lang.steps["lasts"].format(step=do(lang, r.task, s.id), time=took(lang, t, "nom"))
                 if r.kind == "team" else do(lang, r.task, s.id)
                 for s, owner, t in zip(TASKS[r.task], r.part, r.minutes or r.part) if owner == who]
        frame = framed(lang, "part" if r.kind == "team" else "was_to", gender(p))
        out.append(frame.format(a=person(lang, p), list=listed(lang, items)))
    return lang.fill(" ".join(out))


def checked(lang: Language, r: Record) -> str:
    """What was done, in the job's order, a sentence for each run of one
    person's steps; who did nothing; the rest not done; then who checks
    the work. A list per person would tell a step before the one it
    needs («Злата поставила саджанець у яму. Василь викопав яму»), and
    the check said first would come before the work it checks."""
    owner = dict(zip(r.order, r.part))
    runs = [(who, [s for s, _ in run])
            for who, run in itertools.groupby(((s, owner[s]) for s in r.done), key=lambda e: e[1])]
    out = []
    for who, ids in runs:
        p = r.people[who]
        out.append(framed(lang, "did", gender(p)).format(
            a=person(lang, p), list=listed(lang, [done(lang, r.task, s, gender(p)) for s in ids])))
    out += [framed(lang, "none", gender(p)).format(a=person(lang, p), list="")
            for who, p in enumerate(r.people[:2]) if who not in {w for w, _ in runs}]
    c = r.people[2]
    out += [lang.steps["rest"], framed(lang, "checked", gender(c)).format(a=person(lang, c))]
    return lang.fill(" ".join(out))


def opening(lang: Language, r: Record) -> list[str]:
    g = lang.steps
    if r.kind == "plan":
        return [lang.fill(g["rule"]), goal(lang, r), needs(lang, r)]
    if r.kind == "tools":
        return [wants(lang, r), has(lang, r)]
    a, b = (person(lang, p) for p in r.people[:2])
    if r.kind == "team":       # «each of them» once the two are named
        team = framed(lang, "team", pair(r)).format(a=a, b=b, goal=g["tasks"][r.task]["goal"])
        return [lang.fill(g["rule"]), lang.fill(f"{team} {g['each']}"), parts(lang, r), needs(lang, r)]
    shared = framed(lang, "shared", pair(r)).format(a=a, b=b, goal=g["tasks"][r.task]["goal"])
    return [lang.fill(f"{shared} {parts(lang, r)}"), checked(lang, r)]


def ask(lang: Language, r: Record, q: Question) -> str:
    g = lang.steps
    if q.kind in ("end", "first", "left"):
        return lang.fill(g[q.kind])
    if q.kind in ("wait", "alone", "did"):
        p = r.people[q.who]
        return lang.fill(framed(lang, "did_all" if q.kind == "did" else q.kind, gender(p)).format(
            a=person(lang, p)))
    if q.kind == "whose":
        return lang.fill(g["whose"].format(step=do(lang, r.task, q.a)))
    a = person(lang, r.person)
    if q.kind == "start":
        return lang.fill(g["start"])
    if q.kind == "now":
        said = g["done"].format(a=a, list=listed(lang, [done(lang, r.task, s, r.gender)
                                                         for s in q.done]))
        return lang.fill(f"{said} {g['now'].format(a=a)}")
    if q.kind == "before":
        return lang.fill(g["before"].format(step=do(lang, r.task, q.a)))
    if q.kind == "either":
        return lang.fill(g["either"].format(a=do(lang, r.task, q.a), b=do(lang, r.task, q.b)))
    if q.kind == "which":
        return lang.fill(g["which"].format(a=a, step=do(lang, r.task, q.a)))
    return lang.fill(numbered(lang, q.kind, q.a).format(a=a, tool=tool(lang, q.a, "ask")))


def said(lang: Language, r: Record, q: Question, value) -> str:
    g = lang.steps
    if isinstance(value, bool):
        return lang.answers["yes" if value else "no"]
    if q.kind in ("end", "alone"):
        return lang.fill(capital(g[f"{q.kind}_answer"].format(time=took(lang, value, "acc"))))
    if q.kind in ("first", "whose"):
        return person(lang, r.people[value])["nom"] + "."
    if q.kind == "which":
        return capital(tool(lang, value, "answer")) + "."
    items = [do(lang, r.task, s) for s in value]
    if q.kind == "purpose":
        return lang.fill(g["purpose_answer"].format(list=listed(lang, items)))
    return lang.fill(capital(listed(lang, items, "or" if q.kind in ("start", "now") else "and"))) + "."


def render(lang: Language, r: Record) -> str:
    out = opening(lang, r)
    for q in r.questions:
        out.append(f"> {ask(lang, r, q)}")
        out.append(f"< {said(lang, r, q, answer(r, q))}")
    return "\n".join(out)
