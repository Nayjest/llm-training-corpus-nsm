"""python -m unittest training.skills_over_text.test_human

A reply's number is the first it says, in digits or in words of its
language, in any case or gender; an English answer is a number only when
it is a number alone. With the sources fetched, every language asks the
same Belebele items, and the right option of each number question says
its number in every language."""

from __future__ import annotations

import math
import unittest

from training.skills_over_text import human


class FirstNumber(unittest.TestCase):
    def test_digits_and_words(self) -> None:
        for lang, reply, value in [
            ("en", "He has 13 pages.", 13), ("en", "Thirteen.", 13), ("en", "one hundred and five", 105),
            ("uk", "Дві.", 2), ("uk", "Їх було двадцять три.", 23), ("uk", "Від трьох", 3),
            ("pl", "Dwie osoby", 2), ("pl", "23 764", 23764), ("es", "23 764 km", 23764),
            ("en", "1,000 miles", 1000), ("uk", "2,5", 2.5), ("es", "Un perro y 3 gatos", 3),
            ("en", "Seven, not 4", 7), ("en", "4, not seven", 4),
        ]:
            self.assertTrue(math.isclose(human.first_number(lang, reply), value), (lang, reply))

    def test_no_number(self) -> None:
        for lang, reply in [("en", "Yes."), ("es", "Una casa."), ("uk", "Так.")]:
            self.assertIsNone(human.first_number(lang, reply), (lang, reply))

    def test_bare_number(self) -> None:
        self.assertEqual(human.bare_number("1974"), 1974)
        self.assertEqual(human.bare_number("Seven"), 7)
        for answer in ("Five times", "Thirty Years’ War", "No one", "Within two decades"):
            self.assertIsNone(human.bare_number(answer), answer)


class Sources(unittest.TestCase):
    def setUp(self) -> None:
        if not all((human.DATA / name).exists() for name in human.FILES):
            self.skipTest("the sources are not fetched")

    def test_the_same_items_in_every_language(self) -> None:
        items = human.belebele()
        ids = {lang: [i["id"] for i in items if i["lang"] == lang] for lang in human.CODES}
        self.assertEqual(len(ids["en"]), 885)
        self.assertTrue(all(v == ids["en"] for v in ids.values()))
        self.assertEqual(sum(i["value"] is not None for i in items if i["lang"] == "en"), 19)

    def test_the_right_option_says_the_number(self) -> None:
        for i in human.belebele():
            if i["value"] is not None:
                said = human.first_number(i["lang"], i["options"][i["right"]])
                self.assertEqual(said, i["value"], (i["lang"], i["id"]))

    def test_svamp(self) -> None:
        self.assertEqual(len(human.svamp()), 1000)
