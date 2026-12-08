"""python -m unittest nsm.test_numbers

Number records (core/numbers.py): powers, roots, fractions and decimals,
the number line. Numbers are written as each language writes them, every
answer is exact, and the validator reads the numbers back from the
questions and the points from the drawn line, so a wrong answer, a number
changed in a question or a point drawn elsewhere fails.
"""

from __future__ import annotations

import unittest
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from unittest import mock

from nsm import audit, validate
from nsm.core import numbers
from nsm.core.numbers import Expr, Question
from nsm.core.realize import Language

LANGS = ("en", "es", "pl", "uk")


class Writing(unittest.TestCase):

    def test_each_language_writes_its_numbers(self):
        uk, en = Language.load("uk"), Language.load("en")
        self.assertEqual(numbers.whole(uk, 1000000), "1 000 000")
        self.assertEqual(numbers.whole(uk, 1000), "1000")          # four digits stay together
        self.assertEqual(numbers.whole(en, 1000), "1,000")
        self.assertEqual(numbers.decimal(uk, Fraction(-3, 2)), "−1,5")
        self.assertEqual(numbers.decimal(en, Fraction(1, 8)), "0.125")
        self.assertEqual(numbers.written(en, Expr("pow", 2, 10)), "2¹⁰")
        self.assertEqual(numbers.written(en, Expr("root", 27, 3)), "∛27")

    def test_what_is_written_is_read_back(self):
        for code in LANGS:
            lang = Language.load(code)
            for e in (Expr("n", 12000), Expr("n", -3), Expr("pow", 10, 6), Expr("root", 50, 2),
                      Expr("frac", 6, 8), Expr("dec", 7, 20), Expr("dec", -13, 10)):
                self.assertEqual(numbers.read(lang, numbers.written(lang, e)), e, (code, e))
            self.assertIsNone(numbers.read(lang, "seven"))


class Answers(unittest.TestCase):

    def ask(self, kind, a=None, b=None, r=None):
        return numbers.answer(r or numbers.Record("power", False, ()), Question(kind, a, b))

    def test_powers_and_roots(self):
        self.assertEqual(self.ask("value", Expr("pow", 2, 7)), Expr("n", 128))
        self.assertEqual(self.ask("cube", Expr("n", 6)), Expr("n", 216))
        self.assertEqual(self.ask("zeros", Expr("pow", 10, 7)), Expr("n", 7))
        self.assertEqual(self.ask("more", Expr("pow", 3, 4), Expr("pow", 4, 3)), Expr("pow", 3, 4))
        self.assertEqual(self.ask("value", Expr("root", 1000, 3)), Expr("n", 10))
        self.assertIsNone(self.ask("value", Expr("root", 50, 2)))      # not whole
        self.assertEqual(self.ask("between", Expr("root", 50, 2)), (7, 8))
        self.assertIsNone(self.ask("between", Expr("root", 49, 2)))
        self.assertEqual(self.ask("more", Expr("root", 80, 2), Expr("n", 9)), Expr("n", 9))

    def test_fractions_and_decimals(self):
        self.assertEqual(self.ask("to_decimal", Expr("frac", 3, 8)), Expr("dec", 3, 8))
        self.assertIsNone(self.ask("to_decimal", Expr("frac", 1, 3)))  # it never ends
        self.assertEqual(self.ask("to_fraction", Expr("dec", 7, 20)), Expr("frac", 7, 20))
        self.assertEqual(self.ask("reduce", Expr("frac", 15, 20)), Expr("frac", 3, 4))
        self.assertIsNone(self.ask("more", Expr("frac", 1, 3), Expr("dec", 33, 100)))

    def test_the_line(self):
        r = numbers.Record("line", False, (), -2, 4, (("B", -15), ("A", 3)))
        self.assertEqual(numbers.drawing(r), ["     B                 A",
                                              "|---------|---------|---------|---------|",
                                              "−2        −1        0         1         2"])
        self.assertEqual(self.ask("at", "B", r=r), Expr("dec", -3, 2))
        self.assertEqual(self.ask("right", "B", "A", r=r), "A")
        self.assertEqual(self.ask("nearer", "B", "A", r=r), "A")
        self.assertEqual(self.ask("distance", "A", "B", r=r), Expr("dec", 9, 5))


class Records(unittest.TestCase):

    def test_what_is_made(self):
        made = numbers.made()
        self.assertEqual(Counter(r.kind for r in made),
                         {kind: numbers.RECORDS for kind in numbers.KINDS})
        for r in made:
            self.assertEqual(len(r.questions), 3, r)
            for q in r.questions:
                self.assertIsNotNone(numbers.answer(r, q), (r, q))
            if r.kind != "line":
                asked = [e for q in r.questions for e in (q.a, q.b) if e]
                self.assertEqual(len({numbers.value(e) for e in asked}), len(asked), r)

    def test_spanish_says_u_before_an_o(self):
        lang = Language.load("es")
        q = Question("more", Expr("root", 61, 2), Expr("n", 8))
        self.assertEqual(lang.fill(numbers.ask(lang, q)), "¿Cuál es mayor, √61 u 8?")
        q = Question("more", Expr("pow", 2, 7), Expr("pow", 11, 2))
        self.assertEqual(lang.fill(numbers.ask(lang, q)), "¿Cuál es mayor, 2⁷ u 11²?")
        q = Question("more", Expr("pow", 2, 7), Expr("n", 110))
        self.assertEqual(lang.fill(numbers.ask(lang, q)), "¿Cuál es mayor, 2⁷ o 110?")


class Validator(unittest.TestCase):

    def mutated(self, code: str, change) -> list[str]:
        lang = Language.load(code)
        records = [(r, change(r, text)) for r, text in numbers.records(lang)]
        with mock.patch.object(numbers, "records", lambda _: records):
            return validate.counted(lang)

    def test_the_records_are_clean(self):
        for code in LANGS:
            self.assertEqual(self.mutated(code, lambda r, text: text), [], code)

    def test_a_wrong_answer_is_found(self):
        def wrong(r, text):
            lines = text.split("\n")
            lines[-1] = "< 9." if lines[-1] != "< 9." else "< 8."
            return "\n".join(lines)
        self.assertEqual(len(self.mutated("pl", wrong)), len(numbers.made()))

    def test_a_number_changed_in_a_question_is_found(self):
        # the first digit of the first question one more: its answer no
        # longer follows, but where the answer stays: a root between the same
        # two whole numbers (√50 and √60), a fraction on the same side of a
        # decimal (2/11 and 3/11 are both less than 0,38)
        def changed(r, text):
            if r.kind == "line":
                return text
            lines = text.split("\n")
            i = next(i for i, line in enumerate(lines) if line.startswith("> "))
            j = next(j for j, c in enumerate(lines[i]) if c.isdigit())
            digit = str((int(lines[i][j]) + 1) % 10)
            lines[i] = lines[i][:j] + digit + lines[i][j + 1:]
            return "\n".join(lines)
        found = self.mutated("uk", changed)
        self.assertGreaterEqual(len(found), 3 * numbers.RECORDS - 10)

    def test_a_point_drawn_elsewhere_is_found(self):
        def moved(r, text):
            if r.kind != "line":
                return text
            lines = text.split("\n")
            i = next(i for i, line in enumerate(lines) if line.startswith("|")) - 1
            lines[i] = " " + lines[i]
            return "\n".join(lines)
        self.assertEqual(len(self.mutated("en", moved)), numbers.RECORDS)

    def test_the_audit_wants_every_rule(self):
        lang = Language.load("es")
        self.assertEqual(audit.numbering(lang), [])
        broken = {k: v for k, v in lang.numbers.items() if k != "root_rule"}
        self.assertEqual(audit.numbering(replace(lang, numbers=broken)),
                         ["numbers root_rule: missing"])


if __name__ == "__main__":
    unittest.main()
