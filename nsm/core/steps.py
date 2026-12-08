"""Steps records: a job, the steps it takes, which must come first, and
the tool each step takes.

    Кожну справу можна починати лише тоді, коли зроблено все, що треба зробити перед нею.
    Щоб посадити дерево, треба полити саджанець, викопати яму, засипати яму землею й поставити саджанець у яму (не обов'язково в такому порядку).
    Перш ніж полити саджанець, треба поставити саджанець у яму. Перш ніж засипати яму землею, треба поставити саджанець у яму. Перш ніж поставити саджанець у яму, треба викопати яму.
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

The record lists the steps in a drawn order and says so; what someone
has done and every list in an answer follow the job's own order, one
the steps can be done in: «або» where any one of them will do (what one
can start with), «і» where all of them must be done (what comes
before).

The grammar's `steps` section says it: `rule`, `goal`, `needs` and the
questions; `wants` and `has` for the tools; `tasks`, each with its
`goal` and its `steps` (`do`: what to do, «помити овочі»; `done`: what
someone has done, by gender where the language has it); `tools`, each
in the forms `tool_forms` names for a list of what someone has, for an
answer and for a question, `number: pl` where a verb agrees with a
plural («ножиці знадобляться»).
"""

from __future__ import annotations

import functools
import itertools
import random
from collections import Counter
from dataclasses import dataclass

from nsm.core.mind import person
from nsm.core.realize import Language

KINDS = ("plan", "tools")
RECORDS = 60              # records of each kind
PEOPLE = 50               # names a record draws from (names.yaml, by index)


@dataclass(frozen=True, slots=True)
class Step:
    id: str
    needs: tuple[str, ...] = ()   # what must be done first
    tool: str = ""                # what everyone takes for it


# each job in an order its steps can be done in
TASKS: dict[str, tuple[Step, ...]] = {
    "soup": (Step("wash"), Step("pour"), Step("cut", ("wash",), "knife"),
             Step("boil", ("pour",)), Step("add", ("cut", "boil")), Step("stir", ("add",), "spoon")),
    "birdhouse": (Step("mark", (), "pencil"), Step("saw", ("mark",), "saw"),
                  Step("nail", ("saw",), "hammer"), Step("paint", ("nail",), "brush"),
                  Step("hang", ("nail",), "ladder")),
    "tree": (Step("dig", (), "shovel"), Step("set", ("dig",)), Step("fill", ("set",), "shovel"),
             Step("water", ("set",), "can")),
    "breakfast": (Step("slice", (), "knife"), Step("butter", ("slice",), "knife"),
                  Step("cheese", (), "knife"), Step("top", ("butter", "cheese")),
                  Step("boil", (), "kettle"), Step("brew", ("boil",))),
    "letter": (Step("write", (), "pen"), Step("fold", ("write",)), Step("address", (), "pen"),
               Step("stamp"), Step("post", ("fold", "address", "stamp"))),
    "shelf": (Step("saw", (), "saw"), Step("drill", (), "drill"),
              Step("screw", ("saw", "drill"), "screwdriver"), Step("books", ("screw",))),
    "gift": (Step("paper", (), "scissors"), Step("wrap", ("paper",)), Step("ribbon", (), "scissors"),
             Step("tie", ("wrap", "ribbon")), Step("card", (), "pen")),
    "pancakes": (Step("eggs"), Step("mix", ("eggs",), "whisk"), Step("heat"),
                 Step("pour", ("mix", "heat")), Step("flip", ("pour",), "spatula")),
}
# the kind of work a tool is for; a record's other tools come from another kind
TOOLS = {"knife": "kitchen", "spoon": "kitchen", "kettle": "kitchen", "whisk": "kitchen",
         "spatula": "kitchen", "saw": "workshop", "hammer": "workshop", "brush": "workshop",
         "ladder": "workshop", "drill": "workshop", "screwdriver": "workshop",
         "shovel": "garden", "can": "garden", "pencil": "desk", "pen": "desk", "scissors": "desk"}
LIKE = {"knife": "scissors", "scissors": "knife"}   # one can do the other's job


@dataclass(frozen=True, slots=True)
class Question:
    kind: str                     # plan: start, now, before, either; tools: which, purpose, need
    a: str = ""                   # a step; purpose, need: a tool
    b: str = ""                   # either: the step after
    done: tuple[str, ...] = ()    # now: the steps done, in the job's own order


@dataclass(frozen=True, slots=True)
class Record:
    kind: str
    task: str
    order: tuple[str, ...]        # the steps in the order the text says them
    person: int = -1              # tools, and who asks what to do now
    tools: tuple[str, ...] = ()   # tools: what the person has, in the order said
    questions: tuple[Question, ...] = ()

    @property
    def gender(self) -> str:
        return "m" if self.person % 2 == 0 else "f"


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


def answer(r: Record, q: Question):
    """A list of steps in the job's own order, True or False, or a tool."""
    task = TASKS[r.task]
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


@functools.cache
def made() -> tuple[Record, ...]:
    """RECORDS of each kind, no job said twice in one order and no one
    wanting one job twice; yes and no come in turn."""
    draw = {"plan": _plan, "tools": _tools}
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
    said = [lang.steps["needs"].format(step=do(lang, r.task, s), list=listed(
        lang, [do(lang, r.task, n) for n in r.order if n in task[s].needs]))
        for s in r.order if task[s].needs]
    return lang.fill(" ".join(said))


def wants(lang: Language, r: Record) -> str:
    g = lang.steps
    return lang.fill(g["wants"].format(a=person(lang, r.person), goal=g["tasks"][r.task]["goal"],
                                       list=listed(lang, [do(lang, r.task, s) for s in r.order])))


def has(lang: Language, r: Record) -> str:
    return lang.fill(lang.steps["has"].format(a=person(lang, r.person), list=listed(
        lang, [tool(lang, t, "has") for t in r.tools])))


def opening(lang: Language, r: Record) -> list[str]:
    if r.kind == "plan":
        return [lang.fill(lang.steps["rule"]), goal(lang, r), needs(lang, r)]
    return [wants(lang, r), has(lang, r)]


def ask(lang: Language, r: Record, q: Question) -> str:
    g, a = lang.steps, person(lang, r.person)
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
