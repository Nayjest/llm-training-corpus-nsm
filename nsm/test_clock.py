"""python -m unittest nsm.test_clock

Clock records (core/clock.py): every time on the dial, full and half,
moved one to eleven hours both ways, half an hour on, hours between
full hours, and moves of two to eleven hours counted one hour at a
time then asked whole. The validator reads the times and hours back
from the words and counts on a dial of its own, each step of a counted
record from the time the step before gave, so a wrong time, a broken
chain or an offset past eleven fails.
"""

from __future__ import annotations

import unittest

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
                self.assertEqual({q.n for q in asked if q.op == op and not q.stepped and q.a == t},
                                 set(range(1, clock.LONGEST + 1)), (op, t))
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

    def test_validator_reads_every_record_back(self):
        for code in LANGS:
            self.assertEqual(validate.clocks(Language.load(code)), [], code)


if __name__ == "__main__":
    unittest.main()
