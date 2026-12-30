"""Calendar records: the days of the week, the months and the seasons.

    > Який день іде після понеділка?
    < Вівторок.
    > Сьогодні п'ятниця. Який день буде через два дні?
    < Неділя.
    > Яка пора року в січні?
    < Зима.
    > Які місяці зимові?
    < Грудень, січень і лютий.
    > Скільки є пір року?
    < Чотири.
    > Які це?
    < Зима, весна, літо й осінь.

Seven days from Monday, twelve months from January, four seasons from
winter, each three months: December, January and February are winter,
as in the north of the Earth, where Ukraine, Poland and Spain lie. A
question is language-neutral: an operation, a day, month or season by
its number, and for `days_later` a number of days. A `days_later` of
two to six days is also asked counted: the record asks tomorrow again
and again from the day the step before gave, and then asks the whole
move, so the answer is the last day counted to. The steps are the
plain `tomorrow` questions, so a counted record needs no template of
its own. A `days_later` also moves a week to `MOST` days on: nine days
from Friday is Sunday; one past a whole number of weeks is also asked
around them: the whole weeks first, which come back to the same day,
then the days left (one of them is tomorrow), then the whole move,
whose answer is the days left's — plain questions again.

A `how_many` is also asked again with a follow-up, «Які це?», in each
of the grammar's `which` wordings, and the answer names them
all in order: the days from Monday, the months from January, the
seasons from winter.

The grammar's `calendar` section says it: `days`, `months` and
`seasons` name them by case (`adj` is the season's adjective: «зимові»,
"winter months"), `day` counts days with the numerals («два дні», «za
pięć dni»), `three` lists three months, `and` joins a longer list; a question's slots are
{day:case}, {month:case}, {season:case} and {n:case}. The answer is a
day, a month or a season in `nom`, or in the case `answers` names for
the operation (Spanish «El martes»), three months, or a number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from nsm.core.arithmetic import number
from nsm.core.realize import Language, capitalized, listed

WEEK, YEAR, SEASONS = 7, 12, 4
LONGEST = 6               # the most days a question moves by within a week
MOST = 3 * WEEK           # `days_later` past a week: seven to twenty-one days
OPERATIONS = ("day_after", "day_before", "tomorrow", "yesterday", "days_later",
              "month_after", "month_before", "season_of", "season_months",
              "season_after", "season_before", "how_many")
# what a question names, and what it moves by: a day on, a day back…
STEPS = {"day_after": ("day", 1), "day_before": ("day", -1), "tomorrow": ("day", 1),
         "yesterday": ("day", -1), "month_after": ("month", 1), "month_before": ("month", -1),
         "season_after": ("season", 1), "season_before": ("season", -1)}
COUNTED = (WEEK, YEAR, SEASONS)   # `how_many`: days in a week, months in a year, seasons
NAMED = ("day", "month", "season")  # what each of COUNTED counts, named in a follow-up
WHICH = 3                 # `how_many`: the follow-up wordings, «Які це?», in each grammar
SLOT = re.compile(r"\{(day|month|season|n):(\w+)\}")


def season(month: int) -> int:
    """December, January and February are winter (0), and so on."""
    return (month + 1) // 3 % SEASONS


def months_of(which: int) -> tuple[int, int, int]:
    """The three months of a season, in their order: winter is December,
    January, February."""
    return tuple((3 * which - 1 + i) % YEAR for i in range(3))


@dataclass(frozen=True, slots=True)
class Question:
    op: str
    a: int = 0            # a day (0 is Monday), a month (0 is January), a
    #                       season (0 is winter), or what `how_many` counts
    n: int = 0            # `days_later`: how many days on
    stepped: bool = False  # `days_later`: ask it one day at a time, then whole
    around: bool = False   # `days_later` past a week: the weeks, the rest, the whole
    then: int = -1         # `how_many`: the `which` wording asked after; -1: none

    @property
    def asks(self) -> str:
        """What the question names: a day, a month or a season."""
        if self.op in STEPS:
            return STEPS[self.op][0]
        return {"days_later": "day", "season_of": "month", "season_months": "season"}.get(
            self.op, "")

    @property
    def answer(self) -> tuple[str, int | tuple[int, ...]]:
        """What kind of thing the answer is, and which."""
        if self.op in STEPS:
            kind, step = STEPS[self.op]
            return kind, (self.a + step) % {"day": WEEK, "month": YEAR, "season": SEASONS}[kind]
        if self.op == "days_later":
            return "day", (self.a + self.n) % WEEK
        if self.op == "season_of":
            return "season", season(self.a)
        if self.op == "season_months":
            return "months", months_of(self.a)
        return "number", COUNTED[self.a]


def questions() -> list[Question]:
    """Every day a day on and back, tomorrow and yesterday, two to six
    days on and the same counted one day at a time, a week to `MOST`
    days on, and those past whole weeks asked around them; every month
    a month on and back, and its season; every season its months, a
    season on and back; and how many days, months and seasons there
    are, also followed by «Які це?» in each wording."""
    days, months, seasons = range(WEEK), range(YEAR), range(SEASONS)
    return ([Question(op, d) for op in ("day_after", "day_before", "tomorrow", "yesterday")
             for d in days]
            + [Question("days_later", d, n) for d in days for n in range(2, LONGEST + 1)]
            + [Question("days_later", d, n, stepped=True) for d in days
               for n in range(2, LONGEST + 1)]
            + [Question("days_later", d, n) for d in days for n in range(WEEK, MOST + 1)]
            + [Question("days_later", d, n, around=True) for d in days
               for n in range(WEEK + 1, MOST + 1) if n % WEEK]
            + [Question(op, m) for op in ("month_after", "month_before", "season_of")
               for m in months]
            + [Question(op, s) for op in ("season_months", "season_after", "season_before")
               for s in seasons]
            + [Question("how_many", i) for i in range(len(COUNTED))]
            + [Question("how_many", i, then=w) for i in range(len(COUNTED))
               for w in range(WHICH)])


def records(lang: Language) -> list[tuple[Question, str]]:
    return [(q, render(lang, q)) for q in questions()]


def name(lang: Language, kind: str, which: int, case: str) -> str:
    """A day, a month or a season in a case: «понеділка», "Monday"."""
    return lang.calendar[{"day": "days", "month": "months", "season": "seasons"}[kind]][case][which]


def days(lang: Language, n: int, case: str) -> str:
    """«два дні», «п'ять днів», "two days"."""
    return lang.counted_word(lang.calendar["day"], case, n)


def every(lang: Language, which: int) -> str:
    """All the days, months or seasons in order, joined: «Зима, весна,
    літо й осінь»."""
    kind = NAMED[which]
    names = [name(lang, kind, i, "nom") for i in range(COUNTED[which])]
    return listed(names, lang.calendar["and"])


def render(lang: Language, q: Question) -> str:
    """The question and its answer, as two marked lines; a `how_many`
    with `then` asks which they are next and names them all. A stepped
    `days_later` asks tomorrow one day at a time from `a`, each step
    starting at the day the step before gave, and then asks the whole
    move from `a`. One around the weeks asks the whole weeks from `a`,
    then the days left (tomorrow, if one), then the whole move."""
    if q.around:
        rest = q.n % WEEK
        left = Question("tomorrow", q.a) if rest == 1 else Question("days_later", q.a, rest)
        return "\n".join(render(lang, one) for one in
                         (Question("days_later", q.a, q.n - rest), left,
                          Question("days_later", q.a, q.n)))
    if q.stepped:
        lines, at = [], q.a
        for _ in range(q.n):
            lines.append(render(lang, Question("tomorrow", at)))
            at = (at + 1) % WEEK
        lines.append(render(lang, Question("days_later", q.a, q.n)))
        return "\n".join(lines)
    def slot(match: re.Match) -> str:
        kind, case = match.groups()
        return days(lang, q.n, case) if kind == "n" else name(lang, kind, q.a, case)

    frame = lang.calendar[q.op]
    if q.op == "how_many":
        frame = frame[q.a]
    question = lang.fill(SLOT.sub(slot, frame))
    kind, which = q.answer
    if kind == "number":
        said = number(lang, which)
    elif kind == "months":
        said = lang.calendar["three"].format(*(name(lang, "month", m, "nom") for m in which))
    else:
        own = lang.calendar.get("answers", {}).get(q.op, f"{{{kind}:nom}}")
        said = SLOT.sub(lambda m: name(lang, kind, which, m.group(2)), own)
    out = f"> {capitalized(question)}\n< {capitalized(lang.fill(said))}."
    if q.then >= 0:
        asked = lang.calendar["which"][q.then]
        out += f"\n> {lang.fill(asked)}\n< {capitalized(lang.fill(every(lang, q.a)))}."
    return out
