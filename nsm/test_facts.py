"""The arithmetic facts a text shows (nsm.core.facts), and the release's
probe keeping the held facts out of train even inside a step.

    python -m unittest nsm.test_facts
"""

import unittest

from nsm.core.facts import in_digits, in_words
from nsm.core.realize import Language
from nsm.core.symbolic.base import Record
from nsm.release import Held, Item


class Digits(unittest.TestCase):
    def test_every_way_a_fact_is_written(self):
        for text in ("3+4", "4 + 3 = 7", "7 - 4", "7 − 3 = 4", "< 4+3=7 ; 7-5=2 ; =2."):
            self.assertIn("sum:3+4", in_digits(text), text)
        for text in ("6*7", "6 × 7 = 42", "42//6", "42 ÷ 6", "42/7=6"):
            self.assertIn("mul:6x7", in_digits(text), text)

    def test_what_is_no_fact(self):
        self.assertEqual(in_digits("43//6"), set())          # not exact
        self.assertEqual(in_digits("3-4"), set())            # below zero
        self.assertNotIn("sum:3+4", in_digits("13+4=17"))    # 13 is no 3
        self.assertNotIn("sum:3+4", in_digits("3.5+4"))

    def test_a_chain_shows_each_pair(self):
        self.assertIn("sum:3+4", in_digits("5+3+4"))


class Words(unittest.TestCase):
    def test_a_step_said_in_words(self):
        uk, en = Language.load("uk"), Language.load("en")
        self.assertIn("sum:3+4", in_words(uk, "Сімдесят сім мінус сімдесят — сім, сім мінус три — чотири."))
        self.assertIn("mul:6x7", in_words(uk, "Скільки буде шість помножити на сім?"))
        self.assertIn("mul:6x7", in_words(en, "What is six times seven?"))

    def test_a_number_is_read_whole(self):
        uk = Language.load("uk")
        self.assertNotIn("sum:3+4", in_words(uk, "Скільки буде тридцять чотири плюс тридцять сім?"))
        self.assertNotIn("sum:3+4", in_words(uk, "чотири плюс тридцять"))


class Probe(unittest.TestCase):
    def test_a_symbolic_record_tags_its_fact(self):
        self.assertIn("mul:6x7", Record("mul_table_words", expr="6*7", form="words").tags)
        self.assertEqual(Record("count_up", n=5).tags, frozenset())

    def test_a_held_fact_in_a_step_goes_to_probe(self):
        held = Held.of(Language.load("uk"))
        ring = Item(type="symbolic", layer=0, text="> Крок за кроком: ...\n< 4+3=7 ; 7-5=2 ; =2.")
        self.assertTrue(held.shows(ring))
        other = Item(type="symbolic", layer=0, text="> Лише результат: 5+3.\n< 8.")
        self.assertFalse(held.shows(other))


if __name__ == "__main__":
    unittest.main()
