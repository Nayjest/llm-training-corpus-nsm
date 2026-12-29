"""Clock records: what time it will be, what it was, how long between.

    > Зараз одинадцята. Котра година буде через три години?
    < Друга.
    > Зараз пів на четверту. Котра година буде через пів години?
    < Четверта.
    > Скільки годин від дев'ятої до дванадцятої?
    < Три години.

A twelve-hour dial, full hours and halves: eleven and three hours is
two, the hour after twelve is one. A question is language-neutral: an
operation, a time and, for `later` and `earlier`, a number of hours.
`later` and `earlier` move every time on the dial — full hours and
halves alike — by one to eleven hours, every offset but the whole
dial, and `between` counts one to eleven hours from a full hour. A
`later` or `earlier` of two to eleven hours is also asked counted:
the record asks it one hour at a time, each step from the time the
step before gave, and then asks the whole move, so the answer is the
last step counted to. The steps are the plain one-hour questions, so
a counted record needs no template of its own. Past the dial, `later`
and `earlier` move by twelve to `MOST` hours too: thirteen hours on
from ten is eleven. A full hour moved by more than the dial is also
asked around it: the whole dial first, which comes back to the same
time, then the hours left, then the whole move, whose answer is the
hours left's — three plain questions again.
The grammar's `clock` section says it: `hours` names the hours 1–12 by
case, `full` and `half` make a time of an hour — «пів на четверту» says
the hour after it, "half past three" the hour itself — and `noun`
counts the hours with the language's numerals («дві години», «п'ять
годин»); `one` says a single hour otherwise in a case («через годину»),
`half_hour` says half an hour («через пів години»).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from nsm.core.realize import Language, capitalized

DIAL = 12                 # hours on the dial
LONGEST = 11              # the most hours a question moves by: every offset but the whole dial
MOST = 2 * DIAL - 1       # `later` and `earlier` past the dial: twelve to twenty-three hours
OPERATIONS = ("later", "earlier", "half_later", "between")
SLOT = re.compile(r"\{(now|n|a|b):(\w+)\}")
HOUR = re.compile(r"\{(hour|next)(?::(\w+))?\}")


@dataclass(frozen=True, slots=True)
class Time:
    hour: int             # 1–12
    half: bool = False    # half past

    def plus(self, halves: int) -> "Time":
        """The time a number of half hours later; back if negative."""
        steps = ((self.hour - 1) * 2 + self.half + halves) % (DIAL * 2)
        return Time(steps // 2 + 1, bool(steps % 2))


@dataclass(frozen=True, slots=True)
class Question:
    op: str
    a: Time
    n: int = 0            # hours: how many later or earlier
    b: Time | None = None  # `between`: the later time
    stepped: bool = False  # `later`/`earlier`: ask it one hour at a time, then whole
    around: bool = False   # `later`/`earlier` past the dial: the dial, the rest, the whole

    @property
    def answer(self) -> Time | int:
        if self.op == "later":
            return self.a.plus(2 * self.n)
        if self.op == "earlier":
            return self.a.plus(-2 * self.n)
        if self.op == "half_later":
            return self.a.plus(1)
        return (self.b.hour - self.a.hour) % DIAL


def questions() -> list[Question]:
    """Every time, full and half, moved by one to eleven hours both
    ways; every time half an hour on; every full hour to the next one
    to eleven hours later; every time counted one hour at a time
    then asked whole, two to eleven hours both ways; every time moved
    twelve to `MOST` hours both ways, and every full hour moved past the
    dial asked around it."""
    full = [Time(h) for h in range(1, DIAL + 1)]
    halves = [Time(h, True) for h in range(1, DIAL + 1)]
    moves = range(1, LONGEST + 1)
    return ([Question("later", t, n) for t in full + halves for n in moves]
            + [Question("earlier", t, n) for t in full + halves for n in moves]
            + [Question("half_later", t) for t in full + halves]
            + [Question("between", t, b=t.plus(2 * n)) for t in full for n in moves]
            + [Question(op, t, n, stepped=True) for op in ("later", "earlier")
               for t in full + halves for n in range(2, LONGEST + 1)]
            + [Question(op, t, n) for op in ("later", "earlier")
               for t in full + halves for n in range(DIAL, MOST + 1)]
            + [Question(op, t, n, around=True) for op in ("later", "earlier")
               for t in full for n in range(DIAL + 1, MOST + 1)])


def records(lang: Language) -> list[tuple[Question, str]]:
    return [(q, render(lang, q)) for q in questions()]


def render(lang: Language, q: Question) -> str:
    """The question and its answer, as two marked lines. A stepped
    question asks one hour at a time from `a`, each step starting at
    the time the step before gave (`earlier` back an hour), and then
    asks the whole move from `a`. A question around the dial asks the
    whole dial from `a`, then the hours left from `a`, then the whole
    move."""
    if q.around:
        return "\n".join(render(lang, Question(q.op, q.a, n))
                         for n in (DIAL, q.n - DIAL, q.n))
    if q.stepped:
        step = -1 if q.op == "earlier" else 1
        lines, at = [], q.a
        for _ in range(q.n):
            one = Question(q.op, at, 1)
            lines.append(render(lang, one))
            at = at.plus(2 * step)
        lines.append(render(lang, Question(q.op, q.a, q.n)))
        return "\n".join(lines)
    values = {"now": q.a, "a": q.a, "b": q.b, "n": q.n}

    def slot(match: re.Match) -> str:
        name, case = match.groups()
        value = values[name]
        return duration(lang, value, case) if name == "n" else time(lang, value, case)

    question = SLOT.sub(slot, lang.clock[q.op]).replace("{half_hour}", lang.clock["half_hour"])
    answer = q.answer
    said = duration(lang, answer, "nom") if isinstance(answer, int) else time(lang, answer, "nom")
    return f"> {capitalized(question)}\n< {capitalized(said)}."


def time(lang: Language, t: Time, case: str) -> str:
    """«третя», «пів на четверту», "half past three", «las tres y media»."""
    frame = lang.clock["half"] if t.half else lang.clock.get("full", "{hour}")

    def hour(match: re.Match) -> str:
        which, own = match.groups()
        n = t.hour % DIAL + 1 if which == "next" else t.hour
        return lang.clock["hours"][own or case][n - 1]

    return HOUR.sub(hour, frame)


def duration(lang: Language, n: int, case: str) -> str:
    """«дві години», «п'ять годин», "an hour" — `one` first."""
    if n == 1 and (own := lang.clock.get("one", {}).get(case)):
        return own
    return lang.counted_word(lang.clock["noun"], case, n)
