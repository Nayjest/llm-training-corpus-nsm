"""python -m unittest nsm.test_shape

Shape records (core/shape.py): a figure or angles drawn on a big grid.
Every answer is the drawing's: a right angle is exactly right, any other
angle asked about lies far from one, the point P never lies near a line;
the validator reads the letters back from the drawing, draws the figure
again from them, so a wrong answer or a letter drawn elsewhere fails.
"""

from __future__ import annotations

import math
import unittest
from collections import Counter
from dataclasses import replace
from unittest import mock

from nsm import audit, validate
from nsm.core import shape
from nsm.core.realize import Language

LANGS = ("en", "es", "pl", "uk")
M = shape.Mark


def record(figure: str, *marks: M, radius: int = 0, size: int = 64) -> shape.Record:
    return shape.Record(size, figure, marks, radius, ())


class Answers(unittest.TestCase):

    def ask(self, r: shape.Record, kind: str, a: str = "", b: str = ""):
        return shape.answer(r, shape.Question(kind, a, b))

    def test_a_tilted_square_and_a_rectangle(self):
        # sides (3, 1) and (-1, 3): four the same, the corners right
        square = record("square", M("A", 10, 10), M("B", 40, 20), M("C", 30, 50), M("D", 0, 40))
        self.assertEqual(self.ask(square, "figure"), "square")
        self.assertEqual(self.ask(square, "angle", "C"), "right")
        self.assertEqual(self.ask(square, "sides"), 4)
        long = record("rectangle", M("A", 10, 10), M("B", 50, 10), M("C", 50, 30), M("D", 10, 30))
        self.assertEqual(self.ask(long, "figure"), "rectangle")
        skew = record("rectangle", M("A", 10, 10), M("B", 50, 10), M("C", 55, 30), M("D", 10, 30))
        self.assertIsNone(self.ask(skew, "figure"))            # not every corner is right

    def test_the_angles_of_a_triangle(self):
        t = record("triangle", M("A", 10, 10), M("B", 50, 10), M("C", 20, 20))
        self.assertEqual(self.ask(t, "angle", "A"), "acute")
        self.assertEqual(self.ask(t, "angle", "C"), "obtuse")
        self.assertEqual(self.ask(t, "corners"), 3)

    def test_where_a_point_lies(self):
        circle = record("circle", M("O", 30, 30), M("P", 30, 41), radius=12)
        self.assertTrue(self.ask(circle, "inside", "P"))
        self.assertEqual(self.ask(circle, "corners"), 0)
        rays = record("angles", M("O", 10, 10), M("A", 40, 10), M("B", 10, 40), M("P", 20, 20))
        self.assertTrue(self.ask(rays, "inside", "P", "AOB"))
        self.assertEqual(self.ask(rays, "angle", "AOB"), "right")
        out = replace(rays, marks=rays.marks[:3] + (M("P", 5, 20),))
        self.assertFalse(self.ask(out, "inside", "P", "AOB"))

    def test_the_bigger_angle_only_when_it_is_plainly_bigger(self):
        three = record("angles", M("O", 10, 10), M("A", 40, 10), M("B", 40, 40), M("C", 10, 40))
        self.assertIsNone(self.ask(three, "bigger", "AOB", "BOC"))    # 45° and 45°
        wide = replace(three, marks=three.marks[:3] + (M("C", 0, 30),))
        self.assertEqual(self.ask(wide, "bigger", "AOB", "BOC"), "BOC")


class Records(unittest.TestCase):

    def test_what_is_made(self):
        made = shape.made()
        self.assertEqual(len(made), len(shape.SIZES) * (len(shape.ORDER) + shape.ANGLES))
        self.assertEqual(Counter(r.figure for r in made)["triangle"], 12)
        answered = Counter(shape.answer(r, q) for r in made for q in r.questions
                           if q.kind == "angle")
        self.assertEqual(set(answered), {"right", "acute", "obtuse"})

    def test_every_drawn_answer_is_plain(self):
        for r in shape.made():
            xy = shape.at(r)
            self.assertTrue(all(shape.EDGE <= v < r.size - shape.EDGE
                                for c in [*xy.values(), *shape.lines(r)] for v in c), r)
            self.assertEqual(shape.shape_of(r), r.figure)
            for q in r.questions:
                value = shape.answer(r, q)
                self.assertIsNotNone(value, (r, q))
                if q.kind == "angle" and value != "right":
                    self.assertGreaterEqual(abs(shape.degrees(*shape._vertex(r, q.a)) - 90),
                                            shape.CLEAR, (r, q))
                if q.kind == "inside":
                    self.assertGreaterEqual(shape._near(r, xy["P"]), shape.MARGIN, r)
                if q.kind == "bigger":
                    a, b = (shape.degrees(*shape._vertex(r, n)) for n in (q.a, q.b))
                    self.assertGreaterEqual(abs(a - b), shape.APART, r)

    def test_the_drawing(self):
        r = record("triangle", M("A", 2, 2), M("B", 7, 2), M("C", 2, 7), size=10)
        rows = shape.picture(r)
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[-3], ". . A # # # # B . .")
        self.assertEqual(rows[2], ". . C . . . . . . .")
        self.assertEqual(rows[3], ". . # # . . . . . .")       # the slope from C down to B
        circle = shape.ring(0, 0, 5)
        self.assertTrue(all(abs(math.hypot(x, y) - 5) < 1 for x, y in circle))
        self.assertEqual(circle, {(x, -y) for x, y in circle})
        self.assertEqual(circle, {(y, x) for x, y in circle})


class Texts(unittest.TestCase):

    def test_every_language_says_and_asks_it(self):
        expected = {"uk": ("Яка це фігура?", "Поза нею."), "en": ("What shape is it?", "Outside."),
                    "es": ("¿Qué figura es?", "Fuera."), "pl": ("Jaka to figura?", "Na zewnątrz.")}
        for code, (what, outside) in expected.items():
            texts = [text for _, text in shape.records(Language.load(code))]
            self.assertFalse([t for t in texts if "{" in t], code)
            self.assertTrue(all(f"> {what}" in t for t in texts if "AOB" not in t), code)
            self.assertTrue(any(f"< {outside}" in t for t in texts), code)

    def test_spanish_says_u_before_o(self):
        lang = Language.load("es")
        asked = lang.fill(shape.ask(lang, shape.Question("angle", "A")))
        self.assertEqual(asked, "¿El ángulo A es recto, agudo u obtuso?")


class Validator(unittest.TestCase):

    def mutated(self, code: str, change) -> list[str]:
        lang = Language.load(code)
        records = [(r, change(r, text)) for r, text in shape.records(lang)]
        with mock.patch.object(shape, "records", lambda _: records):
            return validate.shapes(lang)

    def test_the_records_are_clean(self):
        for code in LANGS:
            self.assertEqual(self.mutated(code, lambda r, text: text), [], code)

    def test_a_wrong_answer_is_found(self):
        def wrong(r, text):
            lines = text.split("\n")
            lines[-1] = "< Inside." if lines[-1] == "< Outside." else "< Outside."
            return "\n".join(lines)
        self.assertEqual(len(self.mutated("en", wrong)), len(shape.made()))

    def test_a_letter_drawn_elsewhere_is_found(self):
        # the letter A, or O of a circle, a cell to the right: no figure
        # is drawn from its letters any more
        def moved(r, text):
            lines = text.split("\n")
            name = "O" if r.figure == "circle" else "A"
            i = next(i for i, line in enumerate(lines[1:], 1) if f" {name} " in f" {line} ")
            cells = lines[i].split(" ")
            j = cells.index(name)
            cells[j], cells[j + 1] = cells[j + 1], name
            lines[i] = " ".join(cells)
            return "\n".join(lines)
        self.assertEqual(len(self.mutated("uk", moved)), len(shape.made()))

    def test_the_audit_wants_every_name(self):
        lang = Language.load("pl")
        self.assertEqual(audit.shaping(lang), [])
        names = {k: v for k, v in lang.shape["names"].items() if k != "circle"}
        broken = {**lang.shape, "names": names}
        self.assertEqual(audit.shaping(replace(lang, shape=broken)), ["shape names: no circle"])


if __name__ == "__main__":
    unittest.main()
