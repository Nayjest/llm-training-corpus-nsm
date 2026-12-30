"""python -m unittest nsm.test_calendar

Calendar records (core/calendar.py): every day a day on and back,
tomorrow and yesterday, two to six days on and the same counted one
day at a time, a week to three weeks on and those past whole weeks
asked around them; every month a month on and back, and its season; every
season its months, a season on and back; how many days, months and
seasons there are. The validator reads the days, months, seasons and
days on back from the words and counts on a week, a year and the
seasons of its own, each step of a counted record from the day the
step before gave, so a wrong day, a broken chain or an offset past
three weeks fails.
"""

from __future__ import annotations

import unittest

from nsm import validate
from nsm.core import calendar
from nsm.core.realize import Language

LANGS = tuple(Language.available())


class Calendar(unittest.TestCase):
    def test_every_offset_from_every_day(self):
        asked = calendar.questions()
        for d in range(calendar.WEEK):
            self.assertEqual({q.n for q in asked if q.op == "days_later" and not q.stepped
                              and not q.around and q.a == d},
                             set(range(2, calendar.MOST + 1)), d)
        stepped = [q for q in asked if q.stepped]
        self.assertEqual({(q.a, q.n) for q in stepped},
                         {(d, n) for d in range(calendar.WEEK) for n in range(2, calendar.LONGEST + 1)})

    def test_counted_asks_whole_last(self):
        stepped = [q for q in calendar.questions() if q.stepped]
        for lang in (Language.load("en"), Language.load("uk")):
            for q in stepped[::5]:
                text = calendar.render(lang, q)
                lines = text.split("\n")
                self.assertEqual(len(lines), 2 * (q.n + 1), text)
                self.assertEqual("\n".join(lines[2 * q.n:]),
                                 calendar.render(lang, calendar.Question("days_later", q.a, q.n)))
                self.assertNotIn("{", text)

    def test_around_asks_weeks_then_rest_then_whole(self):
        around = [q for q in calendar.questions() if q.around]
        self.assertEqual({(q.a, q.n) for q in around},
                         {(d, n) for d in range(calendar.WEEK)
                          for n in range(calendar.WEEK + 1, calendar.MOST + 1) if n % calendar.WEEK})
        lang = Language.load("en")
        self.assertEqual(calendar.render(lang, calendar.Question("days_later", 4, 9, around=True)),
                         "> Today is Friday. What day will it be in seven days?\n< Friday.\n"
                         "> Today is Friday. What day will it be in two days?\n< Sunday.\n"
                         "> Today is Friday. What day will it be in nine days?\n< Sunday.")
        uk = Language.load("uk")
        self.assertIn("буде завтра?", calendar.render(uk, calendar.Question("days_later", 0, 8, around=True)))

    def test_which_names_all_in_order(self):
        lang = Language.load("uk")
        text = calendar.render(lang, calendar.Question("how_many", 2, then=0))
        self.assertEqual(text, "> Скільки є пір року?\n< Чотири.\n> Які це?\n< Зима, весна, літо й осінь.")
        followed = [q for q in calendar.questions() if q.then >= 0]
        self.assertEqual(len(followed), len(calendar.COUNTED) * calendar.WHICH)

    def test_validator_reads_every_record_back(self):
        for code in LANGS:
            self.assertEqual(validate.calendars(Language.load(code)), [], code)

    def test_validator_finds_a_list_out_of_order(self):
        lang = Language.load("uk")
        render = calendar.render

        def swapped(lang, q):
            text = render(lang, q)
            return text.replace("Зима, весна", "Весна, зима") if q.then >= 0 else text

        calendar.render = swapped
        try:
            found = validate.calendars(lang)
        finally:
            calendar.render = render
        self.assertEqual(len(found), calendar.WHICH, found)


if __name__ == "__main__":
    unittest.main()
