"""python -m unittest nsm.test_game

Game records (core/game.py): a tic-tac-toe position drawn as the grid
is drawn; whose turn, a win at hand and where, where to block, who won.
The solver gives every answer, and the validator reads the board back
from the text and solves it again. The city chain (core/chain.py): each
city from the last letter of the one before, none named twice; whether
the rules were kept, which city broke them, the next letter and city.
The pebble game (core/pebbles.py): one to three pebbles a move, the last
one wins; a search finds who wins and with which move.
"""

from __future__ import annotations

import unittest
from dataclasses import replace
from unittest import mock

from nsm import audit, validate
from nsm.core import chain, game, pebbles
from nsm.core.realize import Language

LANGS = tuple(Language.available())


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
                if not isinstance(r, game.Record):
                    continue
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
        records = [(r, changed) for r, text in game.records(lang)
                   for changed in [change(r, text)] if changed != text]
        with mock.patch.object(game, "records", lambda _: records):
            return validate.boards(lang)

    def test_a_wrong_answer_is_found(self):
        def wrong(r, text):
            lines = text.split("\n")
            lines[-1] = "< Ten."
            return "\n".join(lines)
        self.assertEqual(len(self.mutated("en", wrong)), len(game.made()))
        self.assertEqual(len(self.chained("en", wrong)), len(chain.made(Language.load("en"))))
        self.assertEqual(len(self.played("es", wrong)), len(pebbles.made()))

    def played(self, code: str, change) -> list[str]:
        lang = Language.load(code)
        records = [(r, changed) for r, text in game.records(lang)
                   for changed in [change(r, text)] if changed != text]
        with mock.patch.object(game, "records", lambda _: records):
            return validate.piles(lang)

    def test_a_move_against_the_rules_is_found(self):
        # four pebbles taken at once where the text tells a move
        def four(r, text):
            if not isinstance(r, pebbles.Record) or not r.moves:
                return text
            head, rest = text.split("\n", 1)
            cut = head.rindex(f" {r.moves[-1]} ")
            return head[:cut] + " 4 " + head[cut + len(f" {r.moves[-1]} "):] + "\n" + rest
        found = self.played("pl", four)
        self.assertEqual(len(found), sum(1 for r in pebbles.made() if r.moves))
        self.assertTrue(all("rules do not allow" in f for f in found))

    def test_a_player_moving_twice_is_found(self):
        # the second player named for the first: someone moves twice
        def twice(r, text):
            if not isinstance(r, pebbles.Record) or len(r.moves) < 2:
                return text
            lang = Language.load("uk")
            a, b = pebbles.players(lang, r)
            first, second = (a, b) if r.first == 0 else (b, a)
            head, rest = text.split("\n", 1)
            at = head.index(f"{second} бере")
            return head[:at] + first + head[at + len(second):] + "\n" + rest
        found = self.played("uk", twice)
        self.assertEqual(len(found), sum(1 for r in pebbles.made() if len(r.moves) >= 2))

    def chained(self, code: str, change) -> list[str]:
        lang = Language.load(code)
        records = [(r, changed) for r, text in game.records(lang)
                   for changed in [change(r, text)] if changed != text]
        with mock.patch.object(game, "records", lambda _: records):
            return validate.chains(lang)

    def test_a_city_changed_is_found(self):
        # the last city named turned into another the game knows, one that
        # does not fit: a chain that kept the rules breaks, one that broke
        # them breaks twice or by another city
        lang = Language.load("uk")
        names = lang.game["chain"]["cities"]

        def changed(r, text):
            if not isinstance(r, chain.Chain):
                return text
            head, rest = text.split("\n", 1)
            other = next(c for c in names if c not in r.cities
                         and chain.last(lang, c) != chain.last(lang, r.cities[-1])
                         and not chain.fits(lang, r.cities[:-1], c))
            return head.removesuffix(r.cities[-1] + ".") + other + ".\n" + rest
        self.assertEqual(len(self.chained("uk", changed)), len(chain.made(lang)))

    def test_a_city_the_game_does_not_know_is_found(self):
        def unknown(r, text):
            if not isinstance(r, chain.Chain):
                return text
            return text.replace(r.cities[0], "Atlantis", 1)
        found = self.chained("en", unknown)
        self.assertEqual(len(found), len(chain.made(Language.load("en"))))
        self.assertTrue(all("not a chain of cities" in f for f in found))

    def test_a_mark_changed_is_found(self):
        # an O turned into an X: two more X than O, a board no game reaches
        def changed(r, text):
            if not isinstance(r, game.Record):
                return text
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

    def test_the_audit_wants_cities_in_the_alphabet(self):
        lang = Language.load("en")
        table = {**lang.game, "chain": {**lang.game["chain"],
                                        "cities": ["London", "Kraków", "London", "oslo"]}}
        self.assertEqual(audit.chaining(replace(lang, game=table)),
                         ["game chain city London: named twice",
                          "game chain city Kraków: not in the alphabet: ó",
                          "game chain city oslo: no capital"])


class Pebbles(unittest.TestCase):

    def test_the_search(self):
        # what the search finds is the known strategy: leave a multiple of four
        for n in range(60):
            self.assertEqual(pebbles.wins(n), n % 4 != 0, n)
            self.assertEqual(pebbles.winning(n), [n % 4] if n % 4 else [], n)

    def test_the_records(self):
        made = pebbles.made()
        self.assertEqual(len(set(made)), pebbles.START + pebbles.PLAYED + pebbles.OVER)
        over = [r for r in made if pebbles.left(r) == 0]
        on = [r for r in made if pebbles.left(r)]
        self.assertEqual(len(over), pebbles.OVER)
        self.assertEqual(sum(pebbles.answer(r, "can_win") for r in on), len(on) // 2)
        self.assertEqual(sum(pebbles.answer(r, "winner") == r.first for r in over), len(over) // 2)
        for r in made:
            self.assertTrue(pebbles.legal(r), r)
            for kind in pebbles.asked(r):
                self.assertIsNotNone(pebbles.answer(r, kind), (r, kind))

    def test_who_wins_is_asked_only_with_the_rules(self):
        # a text without the rules asks how many are left and who moves;
        # a game before its first move or over always says them
        made = pebbles.made()
        bare = [r for r in made if not r.rule]
        self.assertTrue(bare)
        for r in made:
            if not r.moves or not pebbles.left(r):
                self.assertTrue(r.rule, r)
        for r in bare:
            self.assertEqual(pebbles.asked(r), ("remain", "turn"), r)

    def test_who_wins_without_the_rules_is_found(self):
        # the rules cut from a text that asks who wins
        lang = Language.load("en")
        cut = lang.game["pebbles"]["rules"]
        records = []
        for r, text in game.records(lang):
            if isinstance(r, pebbles.Record) and r.rule and r.moves and pebbles.left(r):
                a, b = pebbles.players(lang, r)
                records.append((r, text.replace(cut.format(a=a, b=b),
                                                lang.game["pebbles"]["play"].format(a=a, b=b))))
        self.assertTrue(records)
        with mock.patch.object(game, "records", lambda _: records):
            found = validate.piles(lang)
        self.assertEqual(len(found), len(records))
        self.assertTrue(all("not the questions" in f for f in found))

    def test_the_audit_wants_every_plural_category(self):
        lang = Language.load("uk")
        self.assertEqual(audit.pebbling(lang), [])
        table = {**lang.game, "pebbles": {**lang.game["pebbles"],
                                          "pile": {"one": "{n}", "many": "{n}"}}}
        self.assertEqual(audit.pebbling(replace(lang, game=table)), ["game pebbles pile: no few"])


class Chains(unittest.TestCase):

    def test_a_letter_as_the_alphabet_counts_it(self):
        uk, es, pl = (Language.load(code) for code in ("uk", "es", "pl"))
        self.assertEqual(chain.last(uk, "Тернопіль"), "л")         # «ь» passed over
        self.assertEqual(chain.first(uk, "Івано-Франківськ"), "і")
        self.assertEqual(chain.first(es, "Ámsterdam"), "a")        # an accent is the same letter
        self.assertEqual(chain.last(es, "Bogotá"), "a")
        self.assertEqual(chain.last(pl, "Kraków"), "w")
        self.assertEqual(chain.last(pl, "Poznań"), "ń")            # a letter of its own

    def test_where_a_chain_breaks(self):
        uk, en = Language.load("uk"), Language.load("en")
        self.assertIsNone(chain.broken(uk, ("Тернопіль", "Луцьк", "Київ", "Вінниця")))
        self.assertEqual(chain.broken(uk, ("Київ", "Рим", "Мадрид")), 1)
        self.assertEqual(chain.broken(en, ("Rome", "Exeter", "Rome")), 2)    # named again
        self.assertEqual(chain.answer(en, ("Rome", "Exeter", "Rome"), "broken"), "Rome")
        self.assertIsNone(chain.answer(en, ("Rome", "Oslo", "Rome", "Lima"), "broken"))  # twice
        self.assertEqual(chain.answer(uk, ("Тернопіль", "Луцьк", "Київ", "Вінниця"), "letter"), "Я")
        self.assertTrue(chain.fits(en, ("Rome", "Exeter"), "Rome") is False)

    def test_the_records(self):
        for code in LANGS:
            lang = Language.load(code)
            made = chain.made(lang)
            self.assertEqual(len({r.cities for r in made}), chain.KEPT + chain.WRONG + chain.TWICE)
            kept = [r for r in made if chain.broken(lang, r.cities) is None]
            self.assertEqual(len(kept), chain.KEPT, code)
            again = 0
            for r in made:
                self.assertTrue(chain.SHORTEST <= len(r.cities) <= chain.LONGEST)
                at = chain.broken(lang, r.cities)
                if at is None:
                    self.assertEqual(sum(chain.fits(lang, r.cities, c) for c in r.offered), 1)
                    again += any(c in r.cities for c in r.offered)
                else:           # broken once: by the rules from the city that broke them
                    rest = r.cities[at:]
                    self.assertIsNone(chain.broken(lang, rest), r)
                    self.assertEqual(len(set(r.cities)), len(r.cities) - (r.cities[at] in r.cities[:at]))
                for kind in chain.asked(r):
                    self.assertIsNotNone(chain.answer(lang, r.cities, kind, r.offered), (r, kind))
            twice = [r for r in made if (at := chain.broken(lang, r.cities)) is not None
                     and r.cities[at] in r.cities[:at]]
            self.assertEqual(len(twice), chain.TWICE, code)
            self.assertGreater(again, 0, code)      # a city named already is offered too

    def test_the_rules_where_the_game_is_not_known(self):
        # English, Spanish and French have no `play` line: every chain says the rules
        for code in LANGS:
            lang = Language.load(code)
            g = lang.game["chain"]
            said = [chain.opening(lang, r).startswith(lang.fill(g["rules"])) for r in chain.made(lang)]
            if code in ("en", "es", "fr"):
                self.assertNotIn("play", g)
                self.assertTrue(all(said), code)
            else:
                self.assertTrue(any(said) and not all(said), code)


if __name__ == "__main__":
    unittest.main()
