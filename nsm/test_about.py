"""python -m unittest nsm.test_about

What it knows of a thing (core/about.py): every card and country asked
in every wording, every fact once, the reply what the card and the
worlds give, two to four sentences.
"""

from __future__ import annotations

import unittest
from collections import Counter

from nsm.core import about, geography, meaning
from nsm.core.realize import Language

LANGS = ("uk", "en", "es", "pl")


class About(unittest.TestCase):
    def test_every_subject_in_every_wording_every_fact_once(self) -> None:
        made = about.made()
        self.assertEqual(len(made), len(set(made)))
        kinds = Counter(r.kind for r in made)
        self.assertEqual(kinds["card"], len(about.cards()) * about.ASKS)
        self.assertEqual(kinds["country"], len(geography.CAPITAL) * about.ASKS)
        self.assertEqual(kinds["fact"], len(about.facts()))
        typed = sum(r.typed for r in made) / len(made)
        self.assertTrue(0.15 < typed < 0.35, typed)

    def test_a_card_is_asked_only_where_every_language_names_it(self) -> None:
        for code in LANGS:
            named = {e.id for e in meaning.entries(code) if e.about}
            self.assertLessEqual(set(about.cards()), named, code)

    def test_replies_say_two_to_four_sentences(self) -> None:
        for code in LANGS:
            lang = Language.load(code)
            for r, text in about.records(lang):
                q, said = text.split("\n")
                self.assertTrue(q.startswith("> ") and said.startswith("< "), text)
                self.assertNotIn("{", text)
                n = len(about.split(said[2:]))
                self.assertTrue(1 <= n <= 4 if r.kind == "fact" else 2 <= n <= 4, text)

    def test_records(self) -> None:
        uk = [t for _, t in about.records(Language.load("uk"))]
        self.assertIn("> Розкажи про котів.\n< Тварина одного виду. Тварини цього виду малі. "
                      "Багато людей живуть із твариною цього виду у своєму домі. "
                      "Кіт живий: він росте й потребує води.", uk)
        self.assertIn("> Розкажи про Польщу.\n< Польща — країна в Європі. "
                      "Столиця Польщі — Варшава, а говорять там польською.", uk)
        en = [t for _, t in about.records(Language.load("en"))]
        self.assertIn("> Tell me about Poland.\n< Poland is a country in Europe. "
                      "Its capital is Warsaw, and people there speak Polish.", en)


if __name__ == "__main__":
    unittest.main()
