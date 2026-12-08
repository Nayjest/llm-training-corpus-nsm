"""python -m unittest nsm.test_game

Game records (core/game.py): a tic-tac-toe position drawn as the grid
is drawn; whose turn, a win at hand and where, where to block, who won.
The solver gives every answer, and the validator reads the board back
from the text and solves it again.
"""

from __future__ import annotations

import unittest
from dataclasses import replace
from unittest import mock

from nsm import audit, validate
from nsm.core import game
from nsm.core.realize import Language

LANGS = ("en", "es", "pl", "uk")


def board(*rows: str) -> dict:
    """A board from its rows, the top one first: «XO.»."""
    return {(x, len(rows) - 1 - i): c for i, row in enumerate(rows)
            for x, c in enumerate(row) if c != "."}


class Solver(unittest.TestCase):

    def test_every_reachable_board_once(self):
        found = game.positions()
        self.assertEqual(len(found), 5478)          # the known count of tic-tac-toe
        self.assertTrue(all(game.reachable(at) for at in found))
        self.assertEqual(sum(1 for at in found if len(at) == 9 and not game.winner(at)), 16)

    def test_what_a_board_gives(self):
        at = board("OX.",
                   ".OX",
                   ".X.")
        ask = lambda kind, mark="": game.answer(at, game.Question(kind, mark))
        self.assertEqual(ask("turn"), "O")
        self.assertTrue(ask("can_win", "O"))
        self.assertEqual(ask("win", "O"), (2, 0))           # «(3; 1)» counted from 1
        self.assertIsNone(ask("win", "X"))                  # not X's turn
        self.assertEqual(ask("moves"), 5)
        blocked = board("O..",
                        "...",
                        "OXX")
        self.assertEqual(game.answer(blocked, game.Question("block", "X")), (0, 1))
        self.assertFalse(game.answer(blocked, game.Question("can_win", "X")))

    def test_a_board_no_game_reaches(self):
        self.assertFalse(game.reachable(board("OO.", "...", "X..")))     # O moved first
        self.assertFalse(game.reachable(board("XXX", "OOO", "...")))     # two rows
        self.assertFalse(game.reachable(board("XXX", "OO.", "O..")))     # O moved after X won
        self.assertTrue(game.reachable(board("XXX", "OO.", "...")))

    def test_the_records(self):
        made = game.made()
        self.assertEqual(len(set(made)), game.PLAYING + game.OVER)
        for r in made:
            at = game.placed(r.board)
            self.assertGreaterEqual(len(at), game.LEAST)
            for q in r.questions:
                self.assertIsNotNone(game.answer(at, q), (r, q))
        wins = [game.answer(game.placed(r.board), q) for r in made for q in r.questions
                if q.kind == "can_win"]
        self.assertEqual(wins.count(True), wins.count(False))


class Texts(unittest.TestCase):

    def test_every_language_draws_and_asks(self):
        for code in LANGS:
            lang = Language.load(code)
            for r, text in game.records(lang):
                self.assertNotIn("{", text, code)
                self.assertIn("\n  1 2 3\n", text, code)
                self.assertEqual(game.asks_square(r), lang.game["cells"] in text, code)

    def test_spanish_says_u_before_o(self):
        lang = Language.load("es")
        self.assertEqual(lang.fill(game.ask(lang, game.Question("turn"))),
                         "¿Quién juega ahora: X u O?")

    def test_a_square_is_written_as_a_point(self):
        self.assertEqual(game.said(Language.load("uk"), (2, 0)), "(3; 1).")
        self.assertEqual(game.said(Language.load("pl"), (2, 0)), "(3, 1).")
        self.assertEqual(game.said(Language.load("en"), ""), "Nobody, it is a draw.")


class Validator(unittest.TestCase):

    def mutated(self, code: str, change) -> list[str]:
        lang = Language.load(code)
        records = [(r, change(r, text)) for r, text in game.records(lang)]
        with mock.patch.object(game, "records", lambda _: records):
            return validate.boards(lang)

    def test_the_records_are_clean(self):
        for code in LANGS:
            self.assertEqual(self.mutated(code, lambda r, text: text), [], code)

    def test_a_wrong_answer_is_found(self):
        def wrong(r, text):
            lines = text.split("\n")
            lines[-1] = "< Ten."
            return "\n".join(lines)
        self.assertEqual(len(self.mutated("en", wrong)), len(game.made()))

    def test_a_mark_changed_is_found(self):
        # an O turned into an X: two more X than O, a board no game reaches
        def changed(r, text):
            lines = text.split("\n")
            i = next(i for i, line in enumerate(lines) if line[:1].isdigit() and "O" in line)
            lines[i] = lines[i][:2] + lines[i][2:].replace("O", "X", 1)
            return "\n".join(lines)
        found = self.mutated("uk", changed)
        self.assertEqual(len(found), len(game.made()))
        self.assertTrue(all("no game reaches" in f for f in found))

    def test_the_audit_wants_every_template(self):
        lang = Language.load("pl")
        self.assertEqual(audit.playing(lang), [])
        table = {k: v for k, v in lang.game.items() if k != "block"}
        self.assertEqual(audit.playing(replace(lang, game=table)), ["game block: missing"])


if __name__ == "__main__":
    unittest.main()
