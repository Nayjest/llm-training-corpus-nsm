"""Numbers in words (core/number_words.py): every number to 999 999 said
in every language and case it is said in, and read back as itself; the
forms a count or a case takes; the numbers of a sentence apart.

    python -m unittest nsm.test_number_words
"""

from __future__ import annotations

import random
import unittest

from nsm.core import arithmetic, number_words
from nsm.core.realize import Language

LANGS = tuple(Language.available())


class Said(unittest.TestCase):
    def test_every_number_reads_back_as_itself(self):
        rng = random.Random(0)
        numbers = [*range(0, 2001), *(rng.randint(0, number_words.TOP) for _ in range(3000)),
                   number_words.TOP]
        for code in LANGS:
            lang = Language.load(code)
            for case in ("nom", *lang.arithmetic["words"].get("cases", {})):
                wrong = [(n, said) for n in numbers
                         if number_words.read(lang, said := number_words.say(lang, n, case)) != [n]]
                self.assertEqual(wrong[:5], [], f"{code} {case}")

    def test_counts_cases_and_compounds(self):
        said = {code: Language.load(code) for code in LANGS}
        cases = [
            ("uk", 21_000, "nom", "двадцять одна тисяча"), ("uk", 22_000, "nom", "двадцять дві тисячі"),
            ("uk", 11_000, "nom", "одинадцять тисяч"), ("uk", 1_005, "nom", "тисяча п'ять"),
            ("uk", 37, "gen", "тридцяти семи"), ("uk", 2_000, "gen", "двох тисяч"),
            ("uk", 21_000, "gen", "двадцяти однієї тисячі"), ("uk", 611, "gen", "шестисот одинадцяти"),
            ("pl", 2_000, "nom", "dwa tysiące"), ("pl", 21_000, "nom", "dwadzieścia jeden tysięcy"),
            ("pl", 1_000, "nom", "tysiąc"), ("pl", 21, "gen", "dwudziestu jeden"),
            ("pl", 101, "gen", "stu jeden"), ("pl", 1, "gen", "jednego"),
            ("pl", 22_000, "gen", "dwudziestu dwóch tysięcy"),
            ("es", 100, "nom", "cien"), ("es", 101, "nom", "ciento uno"), ("es", 21, "nom", "veintiuno"),
            ("es", 21_000, "nom", "veintiún mil"), ("es", 31_000, "nom", "treinta y un mil"),
            ("es", 100_000, "nom", "cien mil"), ("es", 1_000, "nom", "mil"),
            ("en", 23, "nom", "twenty-three"), ("en", 105, "nom", "one hundred and five"),
            ("en", 1_005, "nom", "one thousand and five"), ("en", 2_300, "nom", "two thousand three hundred"),
        ]
        for code, n, case, words in cases:
            self.assertEqual(number_words.say(said[code], n, case), words, (code, n, case))

    def test_arithmetic_says_its_numbers_the_same(self):
        for code in LANGS:
            lang = Language.load(code)
            for n in range(1, arithmetic.BIG + 1):
                self.assertEqual(arithmetic.number(lang, n), number_words.say(lang, n))


class Read(unittest.TestCase):
    def test_the_numbers_of_a_sentence_apart(self):
        uk, es, en = (Language.load(code) for code in ("uk", "es", "en"))
        self.assertEqual(number_words.read(uk, "Від сорока відніми два."), [40, 2])
        self.assertEqual(number_words.read(uk, "від сорока два"), [40, 2])        # two cases
        self.assertEqual(number_words.read(uk, "Скільки буде сто двадцять плюс три?"), [120, 3])
        self.assertEqual(number_words.read(uk, "одна книжка і дві тисячі"), [2000])   # «одна» counts a thousand only
        self.assertEqual(number_words.read(es, "¿Cuál es mayor: siete u ocho?"), [7, 8])
        self.assertEqual(number_words.read(es, "un número, treinta y un mil"), [31_000])
        self.assertEqual(number_words.read(en, "Add thirty-seven and forty-eight."), [37, 48])
        self.assertEqual(number_words.read(en, "Count from 1 to 7 in words."), [])


if __name__ == "__main__":
    unittest.main()
