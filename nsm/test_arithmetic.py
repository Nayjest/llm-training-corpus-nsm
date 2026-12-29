"""python -m unittest nsm.test_arithmetic

Arithmetic written in digits: each operation but counted things, a
product of the times table six times and a division three times, then a
drill of sums and differences; a sum with a number past nine answered
with its steps first. The full read-back is `nsm.validate`'s
(`written_sums`); here the draw is checked directly.
"""

from __future__ import annotations

import random
import unittest
from collections import Counter
from unittest import mock

from nsm.core import arithmetic, conversation
from nsm.core.realize import Language
from nsm.core.story import Library


class Written(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sums = arithmetic.sums(Library.load(), random.Random(0))
        cls.written = arithmetic.written(cls.sums)

    def test_every_operation_in_digits(self) -> None:
        seen = Counter(w.sum for w in self.written)
        for s in self.sums:
            if s.op in arithmetic.DIGITS:
                self.assertEqual(seen[s], {"mul": arithmetic.TABLE_SEEN,
                                           "div": arithmetic.DIVIDED_SEEN}.get(s.op, 1), s)
        self.assertNotIn("add_n", {w.sum.op for w in self.written})

    def test_seen_again_in_another_wording(self) -> None:
        asked = Counter((w.sum, w.ask) for w in self.written)
        self.assertEqual(max(asked.values()), 1)

    def test_the_drill_has_carries_and_one_digit_numbers(self) -> None:
        drill = arithmetic.drill()
        added = [s for s in drill if s.op == "add" and s.past_ten]
        taken = [s for s in drill if s.op == "sub" and s.past_ten]
        carried = [s for s in added if s.a % 10 + s.b % 10 >= 10]
        borrowed = [s for s in taken if s.a % 10 < s.b % 10]
        self.assertTrue(0.3 * len(added) < len(carried) < 0.7 * len(added), len(carried))
        self.assertTrue(0.3 * len(taken) < len(borrowed) < 0.7 * len(taken), len(borrowed))
        self.assertTrue(any(min(s.a, s.b) < arithmetic.TOP for s in added))
        self.assertTrue(all(s.result < arithmetic.WRITTEN_TOP and s.result > 0 for s in drill))

    def test_the_words_records_keep_their_place(self) -> None:
        lang = Language.load("uk")
        library = Library.load()
        said = arithmetic.records(lang, library, random.Random(0))
        words = [(s, arithmetic.render(lang, s, t, library)) for s in self.sums
                 for t in arithmetic.templates(lang, s.op, s.past_ten)]
        self.assertEqual(said[:len(words)], words)
        self.assertEqual(len(said), len(words) + len(self.written) + len(arithmetic.mixed()))
        with mock.patch.object(arithmetic, "written") as written:
            self.assertEqual(arithmetic.records(lang, library, random.Random(0), 4), said[:4])
            written.assert_not_called()
        # A chat can index all three sections and repeat a draw after wrapping.
        with mock.patch.object(arithmetic, "told", wraps=arithmetic.told) as told:
            at = (0, len(words), len(said) - 1, len(said))
            chat = conversation.Conversation(tuple(("arithmetic", i) for i in at))
            parts = conversation.parts(lang, chat)
            self.assertEqual([(r, t) for _, r, t in parts], [said[i % len(said)] for i in at])
            self.assertEqual(told.call_count, 3)

    def test_steps_come_first_and_add_up(self) -> None:
        lang = Language.load("uk")
        ways = Counter()
        for w in self.written:
            steps = arithmetic.chain(w.sum, w.way)
            answer = arithmetic.render_written(lang, w).split("\n")[1]
            closed = any(answer.endswith(" " + c.format(n=w.sum.result))
                         for c in arithmetic.closers(lang))
            self.assertEqual(bool(steps), w.sum.op in ("add", "sub") and closed, answer)
            for x, op, y, z in steps:
                self.assertEqual(x + y if op == "add" else x - y, z)
            if steps:
                self.assertEqual(steps[-1][3], w.sum.result)
                ways[len(steps)] += 1
        self.assertTrue(ways[2] and ways[3], ways)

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

    def test_typed_as_people_type_it(self) -> None:
        lang = Language.load("uk")
        said = [text for _, text in arithmetic.records(lang, Library.load(), random.Random(0))]
        asked = {text.split("\n")[0][2:] for text in said}
        self.assertIn("два плюс два", asked)
        self.assertTrue(any(a.startswith("скільки ") and " на " in a and a[-1].isdigit() for a in asked))
        self.assertTrue(any(a.endswith("=?") for a in asked))
        typed = [a for a in asked if a[:1].islower()]
        self.assertTrue(all(not a.endswith(("?", ".")) for a in typed), typed[:5])

    def test_two_operations_the_product_first(self) -> None:
        for m in arithmetic.mixed():
            expr, _ = arithmetic.mixed_expression(Language.load("en"), m)
            python = expr.replace("×", "*").replace("x", "*").replace("−", "-")
            self.assertEqual(eval(python, {}), m.result, expr)    # noqa: S307 — digits and signs only
        self.assertEqual({m.shape for m in arithmetic.mixed()}, set(arithmetic.MIXED_SHAPES))


if __name__ == "__main__":
    unittest.main()
