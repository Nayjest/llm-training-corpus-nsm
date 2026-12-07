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
LONGEST = 6               # the most hours a question moves by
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
    """Every full hour moved by one to six hours both ways; every time,
    full and half, half an hour on; every full hour to the next one to
    six hours later."""
    full = [Time(h) for h in range(1, DIAL + 1)]
    moves = range(1, LONGEST + 1)
    return ([Question("later", t, n) for t in full for n in moves]
            + [Question("earlier", t, n) for t in full for n in moves]
            + [Question("half_later", t) for t in full + [Time(h, True) for h in range(1, DIAL + 1)]]
            + [Question("between", t, b=t.plus(2 * n)) for t in full for n in moves])


def records(lang: Language) -> list[tuple[Question, str]]:
    return [(q, render(lang, q)) for q in questions()]


def render(lang: Language, q: Question) -> str:
    """The question and its answer, as two marked lines."""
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
