"""python -m unittest nsm.test_predict

Prediction records (core/predict.py): a scene run step by step to what
it comes to. The test finds every answer again without running: the
dominoes that fall as the run of them side by side from the pushed one,
the way each gear turns by trying every way for every gear, the snail's
days and heights and the lamp's colors by arithmetic. The validator
reads the scene and the questions back from the text, so a wrong
answer, gears that are not one machine or a question of the moment a
lamp changes fails.
"""

from __future__ import annotations

import functools
import itertools
import math
import re
import unittest
from collections import Counter
from dataclasses import replace
from unittest import mock

from nsm import audit, validate
from nsm.core import predict
from nsm.core.predict import Question, Record
from nsm.core.realize import Language

LANGS = ("en", "es", "pl", "uk")
load = functools.cache(Language.load)


def run_of(r: Record) -> list[int]:
    """The dominoes side by side with the pushed one, in the way it falls."""
    row = "".join("x" if stands else "." for stands in r.cells)
    where = [i for i, c in enumerate(row) if c == "x"]
    cell = where[r.pushed]
    if r.forward:
        stop = row.find(".", cell)
        cells = range(cell, len(row) if stop < 0 else stop)
    else:
        stop = row.rfind(".", 0, cell)
        cells = range(cell, stop, -1)
    return [where.index(c) for c in cells]


def ways(r: Record) -> dict[int, bool] | None:
    """Every way for every gear tried; the one that keeps each mesh, the
    turned gear as turned, or None where none does."""
    kept = [w for w in itertools.product((True, False), repeat=r.gears)
            if w[r.pushed] == r.forward and all(w[a] != w[b] for a, b in r.meshes)]
    assert len(kept) <= 1, r
    return dict(enumerate(kept[0])) if kept else None


def days(r: Record) -> int:
    return 1 if r.height <= r.up else math.ceil((r.height - r.up) / (r.up - r.down)) + 1


def color_at(r: Record, t: int):
    """The phase t minutes on (t > 0), by the remainder of a whole turn;
    None where it falls on a change."""
    order = r.phases[r.start:] + r.phases[:r.start]
    t %= sum(m for _, m in order)
    for color, minutes in order:
        if t < minutes:
            return color if t else None
        t -= minutes


class Running(unittest.TestCase):

    def test_the_dominoes_fall_as_the_run_beside_the_pushed_one(self):
        for r in predict.made():
            if r.kind == "dominoes":
                self.assertEqual(predict.fallen(r), run_of(r), r)

    def test_the_gears_turn_as_every_way_tried_gives(self):
        for r in predict.made():
            if r.kind == "gears":
                self.assertEqual(predict.turning(r), ways(r), r)

    def test_the_snail_and_the_lamp_by_arithmetic(self):
        for r in predict.made():
            if r.kind == "climb":
                heights = predict.climbed(r)
                self.assertEqual(len(heights), days(r), r)
                self.assertEqual(heights[:-1], [k * (r.up - r.down) for k in range(1, days(r))])
            elif r.kind == "cycle":
                for t in range(1, 3 * predict.MOST):
                    self.assertEqual(predict.shining(r, t), color_at(r, t), (r, t))
                order = r.phases[r.start:] + r.phases[:r.start]
                for i, (color, _) in enumerate(order):
                    # the start comes on again after a whole turn; another, after those before it
                    before = i or len(order)
                    self.assertEqual(predict.until(r, color), sum(m for _, m in order[:before]), r)

    def test_by_hand(self):
        dominoes = Record("dominoes", 1, tuple(c != "." for c in "AB.CDEF.GH"), 3, True,
                          questions=(Question("fallen"), Question("falls", 2), Question("last")))
        self.assertEqual(predict.render(load("uk"), dominoes).split("\n")[1:], [
            "A B . C D E F . G H", "Оля штовхнула доміно D праворуч.",
            "> Скільки доміно впаде?", "< Три.",
            "> Чи впаде доміно C?", "< Ні.",
            "> Яке доміно впаде останнім?", "< Доміно F."])
        self.assertEqual(predict.fallen(replace(dominoes, forward=False)), [3, 2])
        ring = Record("gears", 0, pushed=0, forward=True, meshes=((0, 1), (1, 2), (2, 0)))
        self.assertIsNone(predict.turning(ring))                   # three in a ring jam
        square = replace(ring, meshes=((0, 1), (1, 2), (2, 3), (3, 0)))
        self.assertEqual(predict.turning(square), {0: True, 1: False, 2: True, 3: False})
        snail = Record("climb", height=10, up=3, down=2)
        self.assertEqual(predict.climbed(snail), [1, 2, 3, 4, 5, 6, 7, 10])   # not ten days
        lamp = Record("cycle", phases=((0, 2), (1, 1), (2, 3)), start=1)   # green 1, blue 3, red 2
        self.assertEqual([predict.shining(lamp, t) for t in range(9)],
                         [1, None, 2, 2, None, 0, None, None, 2])   # a minute of green: no inside
        self.assertEqual((predict.until(lamp, 2), predict.until(lamp, 0)), (1, 4))
        self.assertEqual(predict.render(load("en"), replace(lamp, questions=(
            Question("color", 3), Question("until", b=0)))).split("\n"), [
            "The lamp shines red for two minutes, then green for one minute, then blue for"
            " three minutes, and then it all starts again. It has just turned green.",
            "> What color will the lamp shine in three minutes?", "< Blue.",
            "> In how many minutes will the lamp first turn red?", "< In four minutes."])


class Records(unittest.TestCase):

    def test_kinds_and_balance(self):
        made = predict.made()
        self.assertEqual(Counter(r.kind for r in made), {k: predict.RECORDS for k in predict.KINDS})
        half = predict.RECORDS // 2
        answers = Counter((r.kind, q.kind, predict.answer(r, q)) for r in made for q in r.questions
                          if q.kind in ("falls", "turns", "same", "within", "shines", "way"))
        for kind, question in (("dominoes", "falls"), ("gears", "turns"), ("climb", "within"),
                               ("cycle", "shines")):
            self.assertEqual((answers[kind, question, True], answers[kind, question, False]),
                             (half, half), (kind, question))
        self.assertEqual((answers["gears", "same", True], answers["gears", "same", False]),
                         (half // 2, half // 2))
        self.assertEqual([answers["gears", "way", w] for w in (True, False, None)],
                         [half // 2, half // 2, half])

    def test_what_is_asked_can_be_answered(self):
        for r in predict.made():
            for q in r.questions:
                if r.kind == "cycle" and q.a > 0:
                    self.assertIsNotNone(predict.shining(r, q.a), (r, q))   # never at a change
                if q.kind == "until":
                    self.assertNotEqual(q.b, r.phases[r.start][0], r)       # not the one on
                if q.kind == "height":
                    self.assertLess(q.a, days(r), r)                       # before the top
            if r.kind == "dominoes":
                self.assertTrue(2 <= len(predict.fallen(r)) < sum(r.cells) <= 9, r)
                self.assertTrue(10 <= len(r.cells) <= 14, r)
            if r.kind == "gears":
                self.assertIn(r.gears, range(4, 7), r)
                rings = len(r.meshes) - r.gears + 1           # a tree, or one ring more
                self.assertIn(rings, (0, 1) if predict.turning(r) else (1,), r)

    def test_every_number_is_within_ten(self):
        for r in predict.made():
            numbers = [r.height, r.up, r.down, *(m for _, m in r.phases)]
            numbers += [q.a for q in r.questions if r.kind in ("climb", "cycle")]
            numbers += [v for q in r.questions if type(v := predict.answer(r, q)) is int
                        and q.kind not in ("last", "color")]
            self.assertLessEqual(max(numbers), predict.MOST, r)

    def test_every_language_says_each_record_once(self):
        for code in LANGS:
            texts = [text for _, text in predict.records(load(code))]
            self.assertEqual(len(set(texts)), len(texts), code)
            self.assertFalse([t for t in texts if re.search(r"[{}]|  ", t)], code)


class Validator(unittest.TestCase):

    def mutated(self, code: str, change) -> list[str]:
        lang = load(code)
        records = [(r, change(lang, r, text)) for r, text in predict.records(lang)]
        with mock.patch.object(predict, "records", lambda _: records):
            return validate.predicted(lang)

    def test_the_records_are_clean(self):
        for code in LANGS:
            self.assertEqual(self.mutated(code, lambda lang, r, text: text), [], code)

    def test_a_wrong_answer_is_found(self):
        def wrong(lang, r, text):
            q = r.questions[-1]
            value = predict.answer(r, q)
            other = (not value if isinstance(value, bool) else
                     (value + 1) % len(predict.COLORS) if q.kind == "color" else
                     value % 9 + 1 if q.kind != "last" else (value + 1) % sum(r.cells))
            lines = text.split("\n")
            lines[-1] = "< " + predict.said(lang, r, q, other)
            return "\n".join(lines)
        for code in LANGS:
            found = self.mutated(code, wrong)
            self.assertEqual(len(found), len(predict.made()), code)
            self.assertTrue(all("running it gives" in f for f in found), found[:3])

    def test_gears_that_are_not_one_machine_are_found(self):
        def apart(lang, r, text):
            if r.kind != "gears":
                return text
            a, b = r.meshes[0]
            return text.replace(predict.mesh(lang, a, b), predict.mesh(lang, 7, 8), 1)
        found = self.mutated("uk", apart)
        self.assertEqual(len(found), predict.RECORDS)
        self.assertTrue(all("not one machine" in f for f in found), found[:3])

    def test_a_question_of_the_moment_a_lamp_changes_is_found(self):
        def changing(lang, r, text):
            if r.kind != "cycle":
                return text
            q = r.questions[0]
            change = next(t for t in range(1, predict.MOST + 1) if predict.shining(r, t) is None)
            return text.replace(predict.ask(lang, r, q), predict.ask(lang, r, replace(q, a=change)))
        found = self.mutated("es", changing)
        self.assertEqual(len(found), predict.RECORDS)
        self.assertTrue(all("the moment the lamp changes" in f for f in found), found[:3])

    def test_the_audit_wants_every_form(self):
        lang = load("pl")
        self.assertEqual(audit.predicting(lang), [])
        cycle = dict(lang.predict["cycle"], colors={"red": "na czerwono"})
        nouns = dict(lang.predict["nouns"], night={"gender": "f", "nom": "noc", "obj": "noc",
                                                   "pl": "noce"})
        broken = replace(lang, predict=dict(lang.predict, cycle=cycle, nouns=nouns))
        self.assertEqual(audit.predicting(broken), [
            "predict cycle colors: no green", "predict cycle colors: no blue",
            "predict cycle colors: no yellow", "predict nouns night: no genpl"])


if __name__ == "__main__":
    unittest.main()
