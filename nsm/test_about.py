"""python -m unittest nsm.test_about

What it knows of a thing (core/about.py): every card and country asked
in every wording, every fact once, the reply what the card and the
worlds give, two to four sentences; a «why» asked bare, answered as the
explanations and the science records answer it, or «I don't know».
"""

from __future__ import annotations

import unittest
from collections import Counter

from nsm.core import about, geography, meaning
from nsm.core.realize import Language

LANGS = tuple(Language.available())


class About(unittest.TestCase):
    def test_every_subject_in_every_wording_every_fact_once(self) -> None:
        made = about.made()
        self.assertEqual(len(made), len(set(made)))
        kinds = Counter(r.kind for r in made)
        self.assertEqual(kinds["card"], len(about.cards()) * about.ASKS)
        self.assertEqual(kinds["country"], len(geography.CAPITAL) * about.ASKS)
        self.assertEqual(kinds["fact"], len(about.facts()))
        self.assertEqual(kinds["why"], 2 * len(about.whys()))
        self.assertEqual(kinds["why_not"], 2 * about.WHY_UNKNOWN)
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
                self.assertTrue(2 <= n <= 4 if r.kind in ("card", "country") else n == 1, text)

    def test_a_why_no_world_answers_is_not_known(self) -> None:
        for code in LANGS:
            lang = Language.load(code)
            answered = {about.question(lang, r) for r in about.made() if r.kind == "why"}
            for r, text in about.records(lang):
                if r.kind == "why_not":
                    q, said = text.split("\n")
                    self.assertNotIn(q[2:], answered)
                    self.assertIn(said[2:], lang.known["dont_know"])

    def test_records(self) -> None:
        uk = [t for _, t in about.records(Language.load("uk"))]
        self.assertIn("> Розкажи про котів.\n< Тварина одного виду. Тварини цього виду малі. "
                      "Багато людей живуть із твариною цього виду у своєму домі. "
                      "Кіт живий: він росте й потребує води.", uk)
        # a country in one of the forms of `about.country`
        poland = next(t for t in uk if t.startswith("> Розкажи про Польщу.\n"))
        self.assertIn(poland.split("\n")[1][2:], {
            "Польща — країна в Європі. Столиця Польщі — Варшава, а говорять там польською.",
            "У Польщі столиця — Варшава, а говорять там польською. Ця країна лежить в Європі.",
            "Столицею Польщі є Варшава. Ця країна лежить в Європі, і люди там говорять польською."})
        self.assertIn("> Чому вночі погано видно?\n< Бо вночі темно, а коли темно, погано видно.", uk)
        grass = next(t for t in uk if t.startswith("> Чому трава зелена?\n"))
        self.assertIn(grass.split("\n")[1][2:], Language.load("uk").known["dont_know"])
        en = [t for _, t in about.records(Language.load("en"))]
        self.assertIn(next(t for t in en if t.startswith("> Tell me about Poland.\n")).split("\n")[1][2:], {
            "Poland is a country in Europe. Its capital is Warsaw, and people there speak Polish.",
            "The capital of Poland is Warsaw, and Polish is spoken there. The country lies in Europe.",
            "Poland lies in Europe. People there speak Polish, and the capital is Warsaw."})


if __name__ == "__main__":
    unittest.main()
