"""python -m unittest nsm.test_clock

Clock records (core/clock.py): every time on the dial, full and half,
moved one to twenty-three hours both ways, half an hour on, hours
between full hours, moves of two to eleven hours counted one hour at a
time then asked whole, and moves of a full hour past the dial asked
around it. The validator reads the times and hours back
from the words and counts on a dial of its own, each step of a counted
record from the time the step before gave, so a wrong time, a broken
chain or an offset past twenty-three fails.
"""

from __future__ import annotations

import unittest
import unittest.mock

from nsm import validate
from nsm.core import clock
from nsm.core.realize import Language

LANGS = tuple(Language.available())


class Clock(unittest.TestCase):
    def test_every_offset_from_every_time(self):
        asked = clock.questions()
        times = [clock.Time(h) for h in range(1, 13)] + [clock.Time(h, True) for h in range(1, 13)]
        for op in ("later", "earlier"):
            for t in times:
                self.assertEqual({q.n for q in asked if q.op == op and not q.stepped
                                  and not q.around and q.a == t},
                                 set(range(1, clock.MOST + 1)), (op, t))
        self.assertEqual({(q.a.hour, (q.b.hour - q.a.hour) % clock.DIAL)
                          for q in asked if q.op == "between"},
                         {(h, n) for h in range(1, 13) for n in range(1, clock.LONGEST + 1)})
        self.assertEqual({q.a for q in asked if q.op == "half_later"}, set(times))

    def test_counted_asks_whole_last(self):
        stepped = [q for q in clock.questions() if q.stepped]
        self.assertEqual(len(stepped), 24 * 10 * 2)
        for lang in (Language.load("en"), Language.load("uk")):
            for q in stepped[::37]:
                text = clock.render(lang, q)
                lines = text.split("\n")
                self.assertEqual(len(lines), 2 * (q.n + 1), text)
                self.assertEqual("\n".join(lines[2 * q.n:]),
                                 clock.render(lang, clock.Question(q.op, q.a, q.n)))
                self.assertNotIn("{", text)

    def test_around_asks_dial_then_rest_then_whole(self):
        around = [q for q in clock.questions() if q.around]
        self.assertEqual({(q.op, q.a.hour, q.n) for q in around},
                         {(op, h, n) for op in ("later", "earlier") for h in range(1, 13)
                          for n in range(clock.DIAL + 1, clock.MOST + 1)})
        lang = Language.load("en")
        self.assertEqual(clock.render(lang, clock.Question("later", clock.Time(10), 13, around=True)),
                         "> It is ten o'clock now. What time will it be in twelve hours?\n"
                         "< Ten o'clock.\n"
                         "> It is ten o'clock now. What time will it be in an hour?\n"
                         "< Eleven o'clock.\n"
                         "> It is ten o'clock now. What time will it be in thirteen hours?\n"
                         "< Eleven o'clock.")
        uk = Language.load("uk")
        self.assertIn("двадцять одну годину",
                      clock.render(uk, clock.Question("earlier", clock.Time(3, True), 21)))

    def test_validator_finds_a_wrong_time_past_the_dial(self):
        lang = Language.load("en")
        render = clock.render

        def wrong(lang, q):
            text = render(lang, q)
            return text.rsplit("\n", 1)[0] + "\n< Two o'clock." if q.around else text

        with unittest.mock.patch.object(clock, "render", wrong):
            self.assertTrue(validate.clocks(lang))

    def test_validator_finds_a_wrong_rest_past_the_dial(self):
        # the hours left asked as the whole move again: each pair still
        # adds up, but the record no longer goes round the dial
        lang = Language.load("en")
        render = clock.render

        def whole_twice(lang, q):
            text = render(lang, q)
            if not q.around:
                return text
            lines = text.split("\n")
            return "\n".join(lines[:2] + lines[4:] + lines[4:])

        with unittest.mock.patch.object(clock, "render", whole_twice):
            self.assertTrue(validate.clocks(lang))

    def test_validator_reads_every_record_back(self):
        for code in LANGS:
            self.assertEqual(validate.clocks(Language.load(code)), [], code)


if __name__ == "__main__":
    unittest.main()
