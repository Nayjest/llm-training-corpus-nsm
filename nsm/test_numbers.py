"""python -m unittest nsm.test_numbers

Number records (core/numbers.py): powers, roots, fractions and decimals,
the number line, right triangles, sine, cosine and tangent. Numbers are
written as each language writes them, every answer is exact, and the
validator reads the numbers back from the questions, the points from the
drawn line and the sides from the triangle, so a wrong answer, a number
changed in a question, a point drawn elsewhere or a side changed fails.
"""

from __future__ import annotations

import math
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
            for e in (Expr("surd", 2, 2), Expr("deg", 30), Expr("sin", 30), Expr("cos", 0),
                      Expr("tan", 60)):
                self.assertEqual(numbers.read(lang, numbers.written(lang, e)), e, (code, e))
            self.assertIsNone(numbers.read(lang, "seven"))
            self.assertIsNone(numbers.read(lang, "sin 20°"))           # no angle of the table

    def test_each_language_names_its_functions(self):
        names = {code: numbers.written(Language.load(code), Expr("tan", 45)) for code in LANGS}
        self.assertEqual(names, {"en": "tan 45°", "es": "tan 45°", "pl": "tg 45°", "uk": "tg 45°"})
        self.assertEqual(numbers.written(Language.load("es"), Expr("sin", 30)), "sen 30°")


class Answers(unittest.TestCase):

    def ask(self, kind, a=None, b=None, r=None, c=None, f=""):
        return numbers.answer(r or numbers.Record("power", False, ()), Question(kind, a, b, c, f))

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

    def test_right_triangles(self):
        n = lambda *xs: [Expr("n", x) for x in xs]
        self.assertEqual(self.ask("hypotenuse", *n(3, 4)), Expr("n", 5))
        self.assertEqual(self.ask("diagonal", *n(2, 3)), Expr("root", 13, 2))
        self.assertIsNone(self.ask("hypotenuse", *n(2, 2)))          # √8 is 2√2: not asked
        self.assertEqual(self.ask("leg", *n(13, 5)), Expr("n", 12))
        self.assertEqual(self.ask("leg", *n(4, 1)), Expr("root", 15, 2))
        self.assertIsNone(self.ask("leg", *n(5, 7)))                 # a leg longer than the hypotenuse
        self.assertIs(self.ask("is_right", *n(5, 13), c=Expr("n", 12)), True)
        self.assertIs(self.ask("is_right", *n(5, 13), c=Expr("n", 11)), False)
        self.assertIsNone(self.ask("is_right", *n(1, 2), c=Expr("n", 3)))   # no triangle
        self.assertIsNone(self.ask("hypotenuse", Expr("root", 2, 2), Expr("n", 1)))

    def test_sine_cosine_tangent(self):
        r = numbers.Record("trig", False, (), sides=(6, 8, 10))     # AC, BC, AB
        self.assertEqual(self.ask("ratio", "A", r=r, f="sin"), Expr("frac", 4, 5))
        self.assertEqual(self.ask("ratio", "A", r=r, f="cos"), Expr("frac", 3, 5))
        self.assertEqual(self.ask("ratio", "A", r=r, f="tan"), Expr("frac", 4, 3))
        self.assertEqual(self.ask("ratio", "B", r=r, f="tan"), Expr("frac", 3, 4))
        self.assertEqual(self.ask("table", Expr("sin", 45)), Expr("surd", 2, 2))
        self.assertEqual(self.ask("table", Expr("cos", 60)), Expr("frac", 1, 2))
        self.assertEqual(self.ask("table", Expr("tan", 60)), Expr("root", 3, 2))
        self.assertEqual(self.ask("angle", Expr("surd", 3, 2), f="cos"), Expr("deg", 30))
        self.assertEqual(self.ask("angle", Expr("n", 1), f="tan"), Expr("deg", 45))
        self.assertIsNone(self.ask("angle", Expr("n", 1), f="sin"))  # 90° is no acute angle
        self.assertEqual(self.ask("more", Expr("sin", 30), Expr("cos", 30)), Expr("cos", 30))
        self.assertIsNone(self.ask("more", Expr("sin", 30), Expr("cos", 60)))   # the same


class Records(unittest.TestCase):

    def test_what_is_made(self):
        made = numbers.made()
        self.assertEqual(Counter(r.kind for r in made),
                         {kind: numbers.RECORDS for kind in numbers.KINDS})
        for r in made:
            self.assertEqual(len(r.questions), 3, r)
            for q in r.questions:
                self.assertIsNotNone(numbers.answer(r, q), (r, q))
            if r.kind not in ("line", "trig"):
                asked = [e for q in r.questions for e in (q.a, q.b, q.c) if e]
                self.assertEqual(len({numbers.value(e) for e in asked}), len(asked), r)
            if r.kind == "trig":
                ac, bc, ab = r.sides
                self.assertEqual(ac * ac + bc * bc, ab * ab, r)
        right = Counter(numbers.answer(r, q) for r in made for q in r.questions
                        if q.kind == "is_right")
        self.assertGreater(min(right.values()), sum(right.values()) / 3, right)   # yes and no
        smallest = Counter(min(r.sides) // math.gcd(*r.sides) for r in made if r.kind == "trig")
        self.assertLess(smallest[3], numbers.RECORDS / 3, smallest)   # 3, 4, 5 not most of them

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
        # decimal (2/11 and 3/11 are both less than 0,38), three sides of no
        # right triangle that still make none (24, 46, 51 and 24, 46, 61)
        def changed(r, text):
            if r.kind in ("line", "trig"):
                return text
            lines = text.split("\n")
            i = next(i for i, line in enumerate(lines) if line.startswith("> "))
            j = next(j for j, c in enumerate(lines[i]) if c.isdigit())
            digit = str((int(lines[i][j]) + 1) % 10)
            lines[i] = lines[i][:j] + digit + lines[i][j + 1:]
            return "\n".join(lines)
        found = self.mutated("uk", changed)
        self.assertGreaterEqual(len(found), 5 * numbers.RECORDS - 30)

    def test_a_side_of_the_triangle_changed_is_found(self):
        def changed(r, text):
            if r.kind != "trig":
                return text
            i = text.index("AB = ") + len("AB = ")
            return text[:i] + "1" + text[i:]
        found = self.mutated("es", changed)
        self.assertEqual(len(found), numbers.RECORDS)
        self.assertTrue(all("no right angle at C" in f for f in found), found[:3])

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
