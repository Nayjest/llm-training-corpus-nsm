"""python -m unittest nsm.test_grid

Grid records (core/grid.py): three points on a grid, said as numbers or
drawn; every answer is the points', and the validator reads the points
back from the text, so a wrong answer or a point drawn elsewhere fails.
"""

from __future__ import annotations

import unittest
from dataclasses import replace
from unittest import mock

from nsm import audit, validate
from nsm.core import grid
from nsm.core.realize import Language

LANGS = tuple(Language.available())
A, B, C = grid.Point("A", 1, 4), grid.Point("B", 4, 4), grid.Point("C", 4, 1)


class Answers(unittest.TestCase):

    def test_the_points_give_every_answer(self):
        points = (A, B, C)
        ask = lambda kind, **kw: grid.answer(points, grid.Question(kind, **kw))
        self.assertEqual(ask("coords", a="C"), (4, 1))
        self.assertEqual(ask("at", x=4, y=4), "B")
        self.assertIsNone(ask("at", x=0, y=0))
        self.assertEqual(ask("right", a="A", b="B"), "B")
        self.assertEqual(ask("below", a="B", b="C"), "C")
        self.assertIsNone(ask("above", a="A", b="B"))          # one row: neither is higher
        self.assertEqual(ask("distance", a="A", b="B"), 3)
        self.assertIsNone(ask("distance", a="A", b="C"))       # not in one row or column
        self.assertEqual(ask("move", a="C", x=-2, y=3), (2, 4))
        self.assertIsNone(ask("move", a="B", x=2))             # off the grid

    def test_a_record_asks_only_what_its_points_answer(self):
        made = grid.made()
        self.assertEqual(len(made), 2 * grid.RECORDS)
        for r in made:
            places = {(p.x, p.y) for p in r.points}
            self.assertEqual(len(places), 3)
            for q in r.questions:
                self.assertIsNotNone(grid.answer(r.points, q), (r, q))
        kinds = {q.kind for r in made for q in r.questions}
        self.assertEqual(kinds, {"coords", "at", "distance", "move", *grid.SIDES})

    def test_the_drawing_puts_each_point_in_its_place(self):
        rows = grid.picture((A, B, C))
        self.assertEqual(rows[grid.SIZE - 1 - 4], "4 . A . . B .")
        self.assertEqual(rows[grid.SIZE - 1 - 1], "1 . . . . C .")
        self.assertEqual(rows[-1], "  0 1 2 3 4 5")


class Texts(unittest.TestCase):

    def test_every_language_says_and_asks_it(self):
        for code in LANGS:
            lang = Language.load(code)
            texts = [text for _, text in grid.records(lang)]
            self.assertFalse([t for t in texts if "{" in t], code)
            drawn = [t for t in texts if "\n  0 1 2 3 4 5\n" in t]
            self.assertEqual(len(drawn), grid.RECORDS, code)

    def test_map_labels_change_neither_the_coordinates_nor_the_correct_point(self):
        maps = [r for r in grid.made() if r.landmarks]
        self.assertEqual(len(maps), grid.RECORDS // 2)
        labels = [k for r in maps for k in r.landmarks]
        self.assertEqual(set(labels), set(grid.LANDMARKS))
        self.assertEqual({labels.count(k) for k in grid.LANDMARKS}, {len(labels) // len(grid.LANDMARKS)})
        for code in LANGS:
            lang = Language.load(code)
            self.assertFalse(audit.gridding(lang))
            for r in maps:
                self.assertEqual(len(set(r.landmarks)), 3)
                for q in r.questions:
                    label = grid.answer(r.points, q)
                    question, response = grid.exchange(lang, r, q)
                    if isinstance(label, str):
                        key = r.landmarks[grid.NAMES.index(label)]
                        self.assertEqual(response.casefold(), lang.grid["map"]["places"][key].casefold() + ".")
                    else:
                        self.assertEqual(response, grid.said(lang, label))
                    self.assertTrue(question)

    def test_a_step_is_one_and_more_are_counted(self):
        expected = {"uk": ("на 1 крок", "на 2 кроки"), "pl": ("o 1 krok", "o 2 kroki"),
                    "en": ("1 step", "2 steps"), "es": ("1 paso", "2 pasos")}
        for code, said in expected.items():
            lang = Language.load(code)
            for n, words in zip((1, 2), said):
                q = grid.Question("move", "A", x=n)
                self.assertIn(words, grid.ask(lang, q), code)

    def test_a_point_named_a_keeps_its_name(self):
        # «Point A is moved», not «Point An is moved»: an article turns
        # into «an», a point's name does not
        lang = Language.load("en")
        asked = lang.fill(grid.ask(lang, grid.Question("above", "A", "E")))
        self.assertIn(": A or E?", asked)
        self.assertIn("Point A is moved", lang.fill(grid.ask(lang, grid.Question("move", "A", y=1))))

    def test_up_and_down_alternate_in_ukrainian(self):
        lang = Language.load("uk")
        asked = [lang.fill(grid.ask(lang, grid.Question("move", "A", y=n))) for n in (2, 5)]
        self.assertIn("кроки вгору", asked[0])
        self.assertIn("кроків угору", asked[1])


class Validator(unittest.TestCase):

    def mutated(self, code: str, change) -> list[str]:
        lang = Language.load(code)
        records = [(r, changed) for r, text in grid.records(lang)
                   for changed in [change(r, text)] if changed != text]
        with mock.patch.object(grid, "records", lambda _: records):
            return validate.grids(lang)

    def test_a_wrong_answer_is_found(self):
        def wrong(r, text):
            lines = text.split("\n")
            lines[-1] = "< (9, 9)." if r.questions[-1].kind in ("move", "coords") else "< 9."
            return "\n".join(lines)
        self.assertTrue(all(self.mutated("en", wrong)))
        self.assertEqual(len(self.mutated("en", wrong)), len(grid.made()))

    def test_a_point_drawn_elsewhere_is_found(self):
        # A moved to the first empty place of its row: the answers that
        # need where A is no longer hold
        def moved(r, text):
            lines = text.split("\n")
            if not r.picture:
                return text
            i = next(i for i, line in enumerate(lines) if line[:1].isdigit() and "A" in line)
            cells = lines[i][2:].split(" ")
            to = cells.index(grid.EMPTY)
            cells[cells.index("A")], cells[to] = grid.EMPTY, "A"
            lines[i] = lines[i][:2] + " ".join(cells)
            return "\n".join(lines)
        found = self.mutated("uk", moved)
        self.assertGreater(len(found), grid.RECORDS // 2)

    def test_wrong_legend_is_rejected(self):
        def broken(r, text):
            return text.replace("A — ", "B — ") if r.landmarks else text
        self.assertGreaterEqual(len(self.mutated("uk", broken)), grid.RECORDS // 2)

    def test_the_audit_wants_every_step_form(self):
        lang = Language.load("uk")
        self.assertEqual(audit.gridding(lang), [])
        broken = {**lang.grid, "steps": {"one": "крок", "many": "кроків"}}
        self.assertEqual(audit.gridding(replace(lang, grid=broken)), ["grid steps: no few"])


if __name__ == "__main__":
    unittest.main()
