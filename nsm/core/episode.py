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
follows from the plan and the events together: why someone took the
next way, what would have happened had one way gone otherwise (a
counterfactual the plan decides), what was planned for a failure that
did or did not come, and whether a word with a definition fits the
person: did they give up, why were they surprised.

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
  (`reveal_late`). The person's need says what they were sure of («вона
  була певна, що вдома не лишилося жодного яйця»), and the other one
  says the opposite at the end.

So a record has one or two people, two or three ways of which none to
all fail, and five ways to tell it; and its four or five questions
differ from story to story: why the next way, a counterfactual (yes or
no, as often in each kind), the plan for a failure, how it ended; of a
detour, whether the person gave up when a way failed (yes or no, as
often); of an irony, whether the trouble was needed or whether the
person knew, and why the other one's words surprised them.

A counterfactual imagines one way otherwise and asks either whether the
person would have taken a later way (`would`) or whether they would have
reached the goal (`would_done`: «Якби сусідки теж не було вдома, чи
спекла б Оля пиріг?»). Had a way that failed worked, they would have
stopped there and reached the goal that way; had the way that worked
failed, they would have gone on to the next, or, where it was the last
way of a detour's plan, had nothing more: «Ні: іншого плану в неї не
було». In an irony the other one would have solved it anyway, so that
end is not asked; nor is one where a way not tried would decide.

Two questions apply a concept card's deeper definition (`CARDS`) to the
story. Giving up is stopping, once what one did has not worked, because
one thinks it cannot: «Чи здалася Оля, коли крамниця була зачинена?» —
«Ні: тоді вона пішла до сусідки», and yes only when the plan's last way
failed. Surprise is something happening that one expected otherwise:
«Чому Оля здивувалася словам Сергія?» — «Бо вона була певна, що вдома
не лишилося жодного яйця», asked of an irony, and as "why" only, since
no story settles a no. The record says the card, so its level is no
lower than the definition's.

Every answer follows from the text: the plan says what comes after a
failure, the events say which ways failed, so a way is taken exactly
when all before it failed. A short plan says nothing after its second
way, so nothing is asked of a third. `settled` says which questions a
story decides; `nsm.validate` reads the record back and answers again.

The grammar's `episode` section says it: the plan's frames (`thought`,
`said`, `if`, `and_if`), the connectives of the tries (`then`, `after`),
the questions and answers (`why`, `would`, `yes`, `no`, `yes_would`,
`no_plan`, `plan_if`, `gave_up`, `gave_up_yes`, `gave_up_no`,
`surprised`) and per errand its sentences (the irony's `setup`, `reveal`
and `reveal_late` by the gender of the other one, who is named with the
planner's `pos`; the goal imagined, `would_done`; what the person had
been sure of, `surprised_a`) and its three ways: what one says one will do (`will`),
the failure as the plan names it (`if_fail`) and as it happens (`fail`,
`because`), the way taken (`go`, `get`), the counterfactuals (`cf_ok`,
`cf_fail`, `would_go`, `would`) and the short answers (`do`, `how`). A
value is a string or, where the words differ by the gender of the one
who acts, a pair `m`, `f`.
"""

from __future__ import annotations

import functools
import random
import zlib
from collections import Counter
from dataclasses import dataclass, replace

from nsm.core.names import PEOPLE, gender, person
from nsm.core.realize import Language
from nsm.core import draws

KINDS = ("detour", "irony")
RECORDS = 144             # records of each kind: each errand twenty-four times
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
QUESTIONS = ("why", "would", "would_done", "plan_if", "how", "done", "easier", "knew",
             "gave_up", "surprised", "first", "purpose")
# the questions answered by applying a concept card's definition to the
# story, and the card: the language must have a word for it
CARDS = {"gave_up": "give_up", "surprised": "surprised"}
# a counterfactual imagines one of the first two ways otherwise: the last
# way of a full plan has no words for it
IMAGINED = WAYS - 1
MOST = 5                  # the questions of a record, at most, before its follow-ups
# follow-ups as a chat asks them, each this share of the records that can
# take it: «Де Оля зрештою дістала яйця? — У сусідки. — Чому?»; and what
# one did first and what for, «— Навіщо?», or the full «Навіщо Оля пішла
# до крамниці?» of a way tried
FOLLOW_UP = 0.5
PURPOSE = 0.5


@dataclass(frozen=True, slots=True)
class Question:
    kind: str             # one of QUESTIONS
    way: int = -1         # why: the way taken; plan_if, gave_up: the way that fails
    cf: int = -1          # would: the way said to go otherwise; would_done: the way imagined
    ok: bool = True       # would: the way before `cf` is said to work (else to fail);
                          # would_done: the way `cf` is
    bare: bool = False    # asked bare, right after the question it follows: «Чому?»
                          # after how it ended, «Навіщо?» after what one did first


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
    would have taken instead; for `would_done`, whether they would have
    reached the goal had way `cf` worked (yes, that way) or had the last
    way of the plan, which worked, failed too (no: nothing was left);
    for `plan_if`, the way planned after `way`; for `how`, the way that
    worked (None where none did); for `done`, whether the goal was
    reached; `easier` and `knew`, whether there was an easier way (yes)
    and whether the person knew of it (no).

    Two answer a question by a concept card's definition. `gave_up`:
    giving up is stopping, once what one did has not worked, because
    one thinks it cannot; so the person gave up when `way` failed if it
    was the plan's last, and went on to the next way otherwise.
    `surprised`: surprise is something happening that one did not
    expect; the one with the plan was sure the thing was not there, and
    the other one said it was all along: so yes, because of what they
    had been sure of."""
    if q.kind == "why":
        return q.way - 1
    if q.kind == "would":
        # the way before cf is imagined working or failing; the ones
        # before it failed as they did
        return (False, q.cf - 1) if q.ok else (True, q.cf)
    if q.kind == "would_done":
        return (True, q.cf) if q.ok else (False, r.length)
    if q.kind == "plan_if":
        return q.way + 1
    if q.kind in ("first", "purpose"):     # the first way; what a way was for: the goal
        return 0 if q.kind == "first" else q.way
    if q.kind == "how":
        return r.fails if r.reached else None
    if q.kind == "done":
        return r.reached
    if q.kind == "gave_up":
        return q.way == r.length - 1, q.way + 1
    if q.kind == "surprised":
        return True
    return q.kind == "easier"            # easier: yes; knew: no


def settled(r: Record, q: Question) -> bool:
    """The story settles the question: a reason for a way taken after
    another; a counterfactual that changes one way and whose end the plan
    decides; a plan for a failure it names; giving up asked of a way that
    failed; an irony's questions of an irony. A way imagined failing
    decides `would_done` only in a detour: in an irony the other one
    would still have solved it."""
    taken = min(r.fails, r.length)
    if q.kind == "why":
        return 1 <= q.way <= taken
    if q.kind == "would":
        return 1 <= q.cf < r.length and (q.cf - 1 < r.fails if q.ok else q.cf - 1 == taken)
    if q.kind == "would_done":
        return q.cf < IMAGINED and (q.cf < r.fails if q.ok else
                                    q.cf == taken == r.length - 1 and r.kind == "detour")
    if q.kind == "plan_if":
        return 0 <= q.way < r.length - 1
    if q.kind == "how":
        return r.reached
    if q.kind == "gave_up":
        return 0 <= q.way < taken
    if q.kind in ("easier", "knew", "surprised"):
        return r.kind == "irony"
    if q.kind == "first":                  # the first way is always tried
        return True
    if q.kind == "purpose":                # what a way was for: only a way tried
        return q.way in tried(r)
    return q.kind == "done"


def consistent(r: Record) -> bool:
    """A plan of two or three ways; a detour fails at least once, an
    irony is solved by the plan and not told to the one who solved it;
    two people where the plan is said or the trouble was not needed;
    every question one the story settles."""
    if r.length not in (SHORT, WAYS) or not all(settled(r, q) for q in r.questions):
        return False
    if r.kind == "detour":
        return 1 <= r.fails <= r.length and len(r.people) == (2 if r.said else 1) and not r.late
    return 0 <= r.fails < r.length and len(r.people) == 2 and not r.said and not r.first


def counterfactuals(r: Record) -> tuple[list[Question], list[Question]]:
    """The counterfactuals the story decides, those answered yes and those
    answered no. Yes: had the way that worked failed, the person would
    have gone on to the next (`would`); had a way that failed worked,
    they would have reached the goal that way (`would_done`). No: had the
    way before a later one worked, they would have stopped there
    (`would`); had the last way of a short detour, which worked, failed
    too, the plan had nothing more (`would_done`)."""
    no = [Question("would", cf=c, ok=True) for c in range(1, r.length) if c - 1 < r.fails]
    yes = [Question("would", cf=r.fails + 1, ok=False)] if r.fails + 1 < r.length else []
    yes += [Question("would_done", cf=w, ok=True) for w in range(min(r.fails, IMAGINED))]
    last = Question("would_done", cf=r.length - 1, ok=False)
    if settled(r, last):
        no.append(last)
    return yes, no


def _balanced(rng: random.Random, given: Counter, kind: str,
              yes: list[Question], no: list[Question]) -> tuple[Question, bool] | None:
    """One of the questions answered yes or no, from the side asked less
    so far; none where only the side asked more by far can be."""
    side = (given[kind, True] < given[kind, False]) if yes and no else bool(yes)
    if not (yes or no) or given[kind, side] > given[kind, not side] + 2:
        return None
    return rng.choice(yes if side else no), side


def _questions(rng: random.Random, r: Record, given: Counter) -> tuple[Question, ...]:
    """Four or five questions: why the person took a later way, what
    would have happened otherwise, what the plan said for a failure, and
    how it ended; of a detour, whether the person gave up when a way
    failed; of an irony, whether there was an easier way or whether they
    knew, and why the other one's words surprised them. A counterfactual
    and giving up are asked yes or no, whichever was given less."""
    out, sides = [], {}
    later = [w for w in tried(r) if w >= 1]
    if later:
        out.append(Question("why", rng.choice(later)))
    pick = _balanced(rng, given, "would", *counterfactuals(r))
    if pick:
        out.append(pick[0])
        sides[pick[0]] = ("would", pick[1])
    out.append(Question("plan_if", rng.choice(range(r.length - 1))))
    out.append(Question(rng.choice(("how", "done")) if r.reached else "done"))
    if r.kind == "irony":
        out += [Question(rng.choice(("easier", "knew"))), Question("surprised")]
    else:
        failed = range(min(r.fails, r.length))
        pick = _balanced(rng, given, "gave_up",
                         [Question("gave_up", w) for w in failed if w == r.length - 1],
                         [Question("gave_up", w) for w in failed if w < r.length - 1])
        if pick:
            out.append(pick[0])
            sides[pick[0]] = ("gave_up", pick[1])
    rng.shuffle(out)
    out = out[:MOST]
    given.update(sides[q] for q in out if q in sides)
    return tuple(_follow_ups(rng, r, out))


def _follow_ups(rng: random.Random, r: Record, out: list[Question]) -> list[Question]:
    """The follow-ups a chat asks bare, drawn after the rest, so they
    change no other question: why the way that worked, right after how
    it ended, in place of its full «why»; and what the person did first,
    then what for — or what one way tried was for, in full."""
    taken = min(r.fails, r.length)
    if (any(q.kind == "how" for q in out) and 1 <= taken < r.length
            and rng.random() < FOLLOW_UP):
        out = [q for q in out if not (q.kind == "why" and q.way == taken)]
        at = next(i for i, q in enumerate(out) if q.kind == "how")
        out.insert(at + 1, Question("why", taken, bare=True))
    if rng.random() < PURPOSE:
        if rng.random() < 0.5:
            out += [Question("first"), Question("purpose", 0, bare=True)]
        else:
            out.append(Question("purpose", rng.choice(list(tried(r)))))
    return out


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
    r = replace(r, questions=_questions(rng, r, given))
    assert consistent(r), r
    return r


@functools.cache
def made() -> tuple[Record, ...]:
    out = []
    for kind in KINDS:
        given = Counter()
        out += [_draw(draws.rng(f"episode:{kind}:{i}"), kind, given, i) for i in range(RECORDS)]
    return tuple(out)


_RECORDS: dict[int, tuple[Language, tuple[tuple[Record, str], ...]]] = {}


def records(lang: Language) -> list[tuple[Record, str]]:
    key = id(lang)
    if key not in _RECORDS:
        _RECORDS[key] = (lang, tuple((r, render(lang, r)) for r in made()))
    return list(_RECORDS[key][1])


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


_STORIES: dict[int, tuple[Language, dict[Record, str]]] = {}


def story(lang: Language, r: Record) -> str:
    key = id(lang)
    entry = _STORIES.get(key)
    if entry is None:
        entry = _STORIES[key] = (lang, {})
    found = entry[1].get(r)
    if found is None:
        found = entry[1][r] = _story(lang, r)
    return found


def _story(lang: Language, r: Record) -> str:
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


def bare(lang: Language, r: Record, q: Question) -> str:
    """A follow-up asked bare: «Чому?» or «А чому?», «Навіщо?» — the
    wording drawn by the record and the question, so it stays the same."""
    found = lang.questions[f"{q.kind}_bare"]
    if isinstance(found, str):
        return found
    return found[zlib.crc32(repr((r.errand, r.people, q.kind, q.way)).encode("utf-8")) % len(found)]


def ask(lang: Language, r: Record, q: Question) -> str:
    s = _Say(lang, r)
    if q.bare:
        return bare(lang, r, q)
    if q.kind == "first":
        return lang.fill(s.section("first_q"))
    if q.kind == "purpose":
        return lang.fill(s.section("purpose", go=s.way(q.way, "go_q")))
    if q.kind == "why":
        text = s.section("why", go=s.way(q.way, "go_q"))
    elif q.kind == "would":
        cond = s.way(q.cf - 1, "cf_ok" if q.ok else "cf_fail")
        text = s.section("would", cond=cond, go=s.way(q.cf, "would_go"))
    elif q.kind == "would_done":
        cond = s.way(q.cf, "cf_ok" if q.ok else "cf_fail")
        text = s.section("would", cond=cond, go=s.of("would_done"))
    elif q.kind == "plan_if":
        text = s.section("plan_if", cond=s.way(q.way, "fail_q"))
    elif q.kind == "gave_up":
        text = s.section("gave_up", cond=s.way(q.way, "because"))
    elif q.kind == "surprised":
        text = s.section("surprised")
    else:
        text = s.of(f"{q.kind}_q")
    return lang.fill(text)


def said(lang: Language, r: Record, q: Question, value) -> str:
    s = _Say(lang, r)
    # a way told again in an answer: as the story told it (`go`), or as
    # the questions say it where the grammar names that key: French
    # answers in the passé composé, «Il est allé au magasin»
    go = s.g.get("answer_way", "go")
    if q.kind == "why":
        text = s.section("because", clause=s.way(value, "because"))
    elif q.kind == "would":
        went, other = value
        text = s.section("yes") if went else s.section("no", would=s.way(other, "would"))
    elif q.kind == "would_done":
        went, way = value
        text = s.section("yes_would", would=s.way(way, "would")) if went else s.section("no_plan")
    elif q.kind == "gave_up":
        last, then = value
        text = s.section("gave_up_yes") if last else s.section("gave_up_no", go=s.way(then, go))
    elif q.kind == "surprised":
        text = s.of("surprised_a")
    elif q.kind == "plan_if":
        text = _cap(s.way(value, "do")) + "."
    elif q.kind == "first":
        text = _cap(s.section("first_a", go=s.way(value, go)))
    elif q.kind == "purpose":
        text = s.of("purpose_a")
    elif q.kind == "how":
        text = s.way(value, "how")
    elif q.kind == "done":
        text = lang.answers["yes" if value else "no"]
    elif q.kind == "easier":
        text = s.of("easier_a")
    else:
        text = lang.answers["no"]
    return lang.fill(text)


def marks(lang: Language, r: Record, text: str) -> tuple:
    """The counterfactuals (corpus.Mark): had a way gone otherwise, the
    answer is not what happened, so a reader who answers from what the
    story told gets each of them wrong at its first word."""
    from nsm.core.corpus import contrast
    return tuple(contrast("episode:counterfactual", n)
                 for n, q in enumerate(r.questions) if q.kind in ("would", "would_done"))


def render(lang: Language, r: Record) -> str:
    out = [story(lang, r)]
    for q in r.questions:
        out.append(f"> {ask(lang, r, q)}")
        out.append(f"< {said(lang, r, q, answer(r, q))}")
    return "\n".join(out)
