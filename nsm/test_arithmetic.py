"""python -m unittest nsm.test_arithmetic

Arithmetic written in digits: each operation but counted things once,
answered in digits, and a two-digit sum or difference asked for its
steps after the answer about half the time. The full read-back is
`nsm.validate`'s (`written_sums`); here the draw is checked directly.
"""

from __future__ import annotations

import random
import unittest
from collections import Counter

from nsm.core import arithmetic
from nsm.core.realize import Language
from nsm.core.story import Library


class Written(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sums = arithmetic.sums(Library.load(), random.Random(0))
        cls.written = arithmetic.written(cls.sums)

    def test_every_operation_once_in_digits(self) -> None:
        self.assertEqual([w.sum for w in self.written],
                         [s for s in self.sums if s.op in arithmetic.DIGITS])
        self.assertNotIn("add_n", {w.sum.op for w in self.written})

    def test_the_words_records_keep_their_place(self) -> None:
        lang = Language.load("uk")
        library = Library.load()
        said = arithmetic.records(lang, library, random.Random(0))
        words = [(s, arithmetic.render(lang, s, t, library)) for s in self.sums
                 for t in arithmetic.templates(lang, s.op, s.past_ten)]
        self.assertEqual(said[:len(words)], words)
        self.assertEqual(len(said), len(words) + len(self.written))

    def test_steps_only_of_two_digit_sums_about_half(self) -> None:
        stepped = [w for w in self.written if arithmetic.stepped(w.sum)]
        shown = [w for w in self.written if w.shown >= 0]
        self.assertTrue(all(arithmetic.stepped(w.sum) for w in shown))
        self.assertTrue(0.35 * len(stepped) < len(shown) < 0.65 * len(stepped), (len(shown), len(stepped)))

    def test_bare_and_spaced_both_come(self) -> None:
        lang = Language.load("en")
        signed = [w for w in self.written if w.sum.op in arithmetic.SIGNED]
        bare = Counter(arithmetic.render_written(lang, w).split("\n")[0][2:][:1].isdigit() for w in signed)
        self.assertTrue(bare[True] > 0.2 * len(signed), bare)
        self.assertTrue(0.3 * len(signed) < sum(w.spaced for w in signed) < 0.7 * len(signed))

    def test_a_colon_keeps_its_spaces(self) -> None:
        lang = Language.load("uk")
        for w in self.written:
            if w.sum.op == "div":
                expr, _ = arithmetic.expression(lang, w)
                if ":" in expr:
                    self.assertIn(f"{w.sum.a} : {w.sum.b}", arithmetic.render_written(lang, w))


if __name__ == "__main__":
    unittest.main()
