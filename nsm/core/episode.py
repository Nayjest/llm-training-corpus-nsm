"""Episode records: a person with a plan and its fallbacks, the world that
breaks some of it, and what would have happened otherwise.

    Увечері до Олі мали прийти гості, і вона хотіла спекти пиріг. Але вдома не лишилося жодного яйця. Оля подумала: «Куплю яйця в крамниці. Якщо крамниця буде зачинена, попрошу в сусідки. А якщо сусідки не буде вдома, піду на ринок». Оля пішла до крамниці, але та була зачинена. Тоді вона пішла до сусідки й позичила в неї кілька яєць. Увечері вона спекла пиріг, і гості з'їли його до крихти.
    > Чому Оля пішла до сусідки?
    < Бо крамниця була зачинена.
    > Якби крамниця була відчинена, чи пішла б Оля до сусідки?
    < Ні: вона купила б яйця в крамниці.
    > Що Оля збиралася зробити, якщо сусідки не буде вдома?
    < Піти на ринок.

A story above the scenes of the packs: they tell one chain of events in
the order it happened and ask what the text says. An episode has a
person's goal, a plan said aloud or thought (a first way and what to do
if it fails, and in a full plan what to do if that fails too), the world
that lets some of the ways fail, and the outcome; what it asks is what
follows from the plan and the events together: why someone took the next way, what would have
happened if one way had not failed (a counterfactual the plan decides),
what was planned for a failure that did or did not come.

The engine is a small planner, not a script. An errand (`ERRANDS`) is
a goal and three ways to reach it, tried in order: eggs for a pie, a
way to the lake, a novel for the book club, a way into a locked flat, a
drill for a shelf, a way to the station. A record's plan has all three
ways or, every third round of the errands, only the first two
(`length`: `WAYS` or `SHORT`, «Якщо крамниця буде зачинена, попрошу в
сусідки» and no more); it draws how many of them fail (the first that
does not is taken, or all fail and the goal is given up), and the way
it is told:

- `detour`: the plan, then each way tried until one works; told in the
  order it happened, or the outcome first and then how it came to be
  (`first`). The plan is thought or said to someone else (`said`).
- `irony`: someone else has already solved it, and the one with the plan
  does not know: told at the start (the reader knows, the person does
  not) or only at the end, when the other says so (`late`). Then the
  plan is never said to that other one, who would have told. Told at
  the start, the other one comes in after the need, as the one who
  solved it («А його сусід по квартирі Сергій купив цей самий роман ще
  місяць тому…»); told late, they are first named when they speak
  (`reveal_late`).

So a record has one or two people, two or three ways of which none to
all fail, and five ways to tell it; and its questions differ from story
to story: why the next way, the counterfactual (yes or no, as often), the
plan for a failure, how it ended, whether the trouble was needed and
whether the person knew.

Every answer follows from the text: the plan says what comes after a
failure, the events say which ways failed, so a way is taken exactly
when all before it failed, and had one not failed, the person would have
reached the goal that way and gone no further. A short plan says
nothing after its second way, so nothing is asked of a third.
`nsm.validate` reads the record back and answers again.

The grammar's `episode` section says it: the plan's frames (`thought`,
`said`, `if`, `and_if`), the connectives of the tries (`then`, `after`),
the questions (`why`, `would`, `yes`, `no`, `plan_if`) and per errand
its sentences (the irony's `setup`, `reveal` and `reveal_late` by the
gender of the other one, who is named with the planner's `pos`) and its
three ways: what one says one will do (`will`),
the failure as the plan names it (`if_fail`) and as it happens (`fail`,
`because`), the way taken (`go`, `get`), the counterfactuals (`cf_ok`,
`cf_fail`, `would_go`, `would`) and the short answers (`do`, `how`). A
value is a string or, where the words differ by the gender of the one
who acts, a pair `m`, `f`.
"""

from __future__ import annotations

import functools
import random
from collections import Counter
from dataclasses import dataclass, replace

from nsm.core.names import PEOPLE, gender, person
from nsm.core.realize import Language

KINDS = ("detour", "irony")
RECORDS = 72              # records of each kind: each errand twelve times
WAYS = 3                  # the ways of a full plan; a short one has SHORT
SHORT = 2
# an errand: its ways in the order the plan tries them; a short plan
# drops the last
ERRANDS = {
    "pie": ("shop", "neighbour", "market"),
    "lake": ("bike", "bus", "train"),
    "book": ("library", "friend", "bookshop"),
    "keys": ("spare", "sister", "locksmith"),
    "shelf": ("neighbour", "brother", "store"),
    "station": ("bus", "taxi", "foot"),
}
# keys of an errand that the other one's gender chooses, not the planner's
OTHER = ("setup", "reveal", "reveal_late", "easier_a")
QUESTIONS = ("why", "would", "plan_if", "how", "done", "easier", "knew")


@dataclass(frozen=True, slots=True)
class Question:
    kind: str             # one of QUESTIONS
    way: int = -1         # why: the way taken; plan_if: the way that fails
    cf: int = -1          # would: the way said to go otherwise
    ok: bool = True       # would: the way `cf` is said to work (else to fail)


@dataclass(frozen=True, slots=True)
class Record:
    kind: str             # detour, irony
    errand: str
    people: tuple[int, ...]   # the planner; the one told or the one who solved it
    fails: int            # how many ways fail, in order: `length` where all do
    first: bool = False   # detour: the outcome told first
    said: bool = False    # detour: the plan said to the other one
    late: bool = False    # irony: the other one's help told only at the end
    length: int = WAYS    # the ways the plan has: WAYS, or SHORT
    questions: tuple[Question, ...] = ()

    @property
    def ways(self) -> tuple[str, ...]:
        return ERRANDS[self.errand][:self.length]

    @property
    def reached(self) -> bool:
        return self.fails < self.length


# --- what follows from the plan and the events --------------------------------

def tried(r: Record) -> list[int]:
    """The ways tried: every one up to the first that works."""
    return list(range(min(r.fails + 1, r.length)))


def answer(r: Record, q: Question):
    """What follows: for `why`, the way whose failure sent the person on;
    for `would`, whether the person would have tried way `cf` had the
    way before it worked (`ok`) or failed (not `ok`), with the way they
    would have taken instead; for `plan_if`, the way planned after
    `way`; for `how`, the way that worked (None where none did); for
    `done`, whether the goal was reached; `easier` and `knew`, whether
    there was an easier way (yes) and whether the person knew of it
    (no)."""
    if q.kind == "why":
        return q.way - 1
    if q.kind == "would":
        # the way before cf is imagined working or failing; the ones
        # before it failed as they did
        return (False, q.cf - 1) if q.ok else (True, q.cf)
    if q.kind == "plan_if":
        return q.way + 1
    if q.kind == "how":
        return r.fails if r.reached else None
    if q.kind == "done":
        return r.reached
    return q.kind == "easier"            # easier: yes; knew: no


def consistent(r: Record) -> bool:
    """A plan of two or three ways; a detour fails at least once, an
    irony is solved by the plan and not told to the one who solved it;
    two people where the plan is said or the trouble was not needed."""
    if r.length not in (SHORT, WAYS):
        return False
    if r.kind == "detour":
        return 1 <= r.fails <= r.length and len(r.people) == (2 if r.said else 1) and not r.late
    return 0 <= r.fails < r.length and len(r.people) == 2 and not r.said and not r.first


def _questions(rng: random.Random, r: Record, given: Counter) -> tuple[Question, ...]:
    """Three or four questions: why the person took a later way, what
    would have happened otherwise (yes or no, whichever was given less,
    and none where only the one asked more by far can be: a short detour
    can only be asked a no), what the plan said for a failure, and how
    it ended; of an irony, whether there was an easier way and whether
    they knew."""
    out = []
    later = [w for w in tried(r) if w >= 1]
    if later:
        out.append(Question("why", rng.choice(later)))
    # would: the way before cf worked (no: they would have stopped there)
    # or a way that worked had failed (yes: they would have gone on)
    no = [Question("would", cf=c, ok=True) for c in range(1, r.length) if c - 1 < r.fails]
    yes = [Question("would", cf=r.fails + 1, ok=False)] if r.fails + 1 < r.length else []
    side = (True if given[True] < given[False] else False) if yes and no else bool(yes)
    pick = rng.choice(yes if side else no) if (yes or no) else None
    if pick and given[side] > given[not side] + 2:
        pick = None          # only the side asked more by far: none this time
    if pick:
        given[side] += 1
        out.append(pick)
    out.append(Question("plan_if", rng.choice(range(r.length - 1))))
    out.append(Question(rng.choice(("how", "done")) if r.reached else "done"))
    if r.kind == "irony":
        out += [Question(rng.choice(("easier", "knew")))]
    rng.shuffle(out)
    return tuple(out[:4])


def _draw(rng: random.Random, kind: str, given: Counter, i: int) -> Record:
    # the errand by turns, and every third round of them a short plan;
    # the rest drawn: how many ways fail, the outcome first or last, the
    # plan thought or written, the help told at once or late
    errand = list(ERRANDS)[i % len(ERRANDS)]
    length = SHORT if i // len(ERRANDS) % 3 == 2 else WAYS
    if kind == "detour":
        said = rng.random() < 1 / 3
        fails = rng.choice((1, 1, 2, 2, 3) if length == WAYS else (1, 1, 2))
        r = Record(kind, errand, tuple(rng.sample(range(PEOPLE), 2 if said else 1)),
                   fails=fails, first=rng.random() < 0.5, said=said, length=length)
    else:
        r = Record(kind, errand, tuple(rng.sample(range(PEOPLE), 2)),
                   fails=rng.randrange(length), late=rng.random() < 0.5, length=length)
    assert consistent(r), r
    return replace(r, questions=_questions(rng, r, given))


@functools.cache
def made() -> tuple[Record, ...]:
    out = []
    for kind in KINDS:
        given = Counter()
        out += [_draw(random.Random(f"episode:{kind}:{i}"), kind, given, i) for i in range(RECORDS)]
    return tuple(out)


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made()]


# --- the text ----------------------------------------------------------------

def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _of(value, g: str) -> str:
    return value[g] if isinstance(value, dict) else value


class _Say:
    """One record's words: the errand's sentences and its ways, each
    chosen by gender and filled with the people's forms."""

    def __init__(self, lang: Language, r: Record):
        self.lang, self.r = lang, r
        self.g = lang.episode
        self.e = self.g["errands"][r.errand]
        genders = [gender(p) for p in r.people]
        self.ga = genders[0]
        self.gb = genders[1] if len(genders) > 1 else self.ga
        pron = self.g["pronouns"]
        self.slots = {"a": person(lang, r.people[0]), **pron[self.ga]}
        if len(r.people) > 1:
            self.slots |= {"b": person(lang, r.people[1]),
                           **{f"b_{k}": v for k, v in pron[self.gb].items()}}

    def _fill(self, value, g: str | None = None, **more) -> str:
        return _of(value, g or self.ga).format(**self.slots, **more)

    def of(self, key: str, **more) -> str:
        g = self.gb if key in OTHER else self.ga
        return self._fill(self.e[key], g, **more)

    def way(self, i: int, key: str) -> str:
        return self._fill(self.e["ways"][self.r.ways[i]][key])

    def section(self, key: str, **more) -> str:
        return self._fill(self.g[key], **more)


def plan(s: _Say) -> str:
    """What the person says they will do: the first way, then for each
    failure the next, as their own words."""
    told = [_cap(s.way(0, "will"))]
    for i in range(1, s.r.length):
        told.append(s.section("if" if i == 1 else "and_if", cond=s.way(i - 1, "if_fail"),
                              then=s.way(i, "will")))
    return s.section("said" if s.r.said else "thought", plan=". ".join(told))


def tries(s: _Say) -> list[str]:
    """Each way tried, until one works or none is left."""
    out = []
    for i in tried(s.r):
        if i == 0:   # a pronoun after the plan, unless the one it was written to could be meant
            who = s.slots["a"]["nom"] if s.r.said and s.ga == s.gb else s.section("first")
        else:
            who = s.section("then" if i == 1 else "after")
        works = i == s.r.fails
        clause = s.e["ways"][s.r.ways[i]].get("clause")
        rest = (s.section("and_clause" if clause else "and", get=s.way(i, "get")) if works
                else s.section("but", fail=s.way(i, "fail")))
        out.append(_cap(" ".join(filter(None, (who, s.way(i, "go")))) + f"{rest}."))
    return out


def story(lang: Language, r: Record) -> str:
    s = _Say(lang, r)
    end = s.of("end_ok" if r.reached else "end_fail")
    if r.kind == "detour" and r.first:
        told = [s.of("first_ok" if r.reached else "first_fail"), s.of("need_then"),
                plan(s), *tries(s)]
    elif r.kind == "detour":
        told = [s.of("goal"), s.of("need"), plan(s), *tries(s), end]
    elif r.late:             # the other one first named when they tell
        told = [s.of("goal"), s.of("need_think"), plan(s), *tries(s),
                s.of("reveal_late"), s.of("irony_end")]
    else:
        told = [s.of("goal"), s.of("need_think"), s.of("setup"), plan(s),
                *tries(s), s.of("reveal"), s.of("irony_end")]
    return lang.fill(" ".join(map(_cap, told)))


def ask(lang: Language, r: Record, q: Question) -> str:
    s = _Say(lang, r)
    if q.kind == "why":
        text = s.section("why", go=s.way(q.way, "go_q"))
    elif q.kind == "would":
        cond = s.way(q.cf - 1, "cf_ok" if q.ok else "cf_fail")
        text = s.section("would", cond=cond, go=s.way(q.cf, "would_go"))
    elif q.kind == "plan_if":
        text = s.section("plan_if", cond=s.way(q.way, "fail_q"))
    else:
        text = s.of(f"{q.kind}_q")
    return lang.fill(text)


def said(lang: Language, r: Record, q: Question, value) -> str:
    s = _Say(lang, r)
    if q.kind == "why":
        text = s.section("because", clause=s.way(value, "because"))
    elif q.kind == "would":
        went, other = value
        text = s.section("yes") if went else s.section("no", would=s.way(other, "would"))
    elif q.kind == "plan_if":
        text = _cap(s.way(value, "do")) + "."
    elif q.kind == "how":
        text = s.way(value, "how")
    elif q.kind == "done":
        text = lang.answers["yes" if value else "no"]
    elif q.kind == "easier":
        text = s.of("easier_a")
    else:
        text = lang.answers["no"]
    return lang.fill(text)


def render(lang: Language, r: Record) -> str:
    out = [story(lang, r)]
    for q in r.questions:
        out.append(f"> {ask(lang, r, q)}")
        out.append(f"< {said(lang, r, q, answer(r, q))}")
    return "\n".join(out)
