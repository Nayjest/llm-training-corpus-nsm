"""python -m unittest nsm.test_known

Questions with no text: each is answered from the geography world, or
«I don't know» where the world does not hold it. The full read-back is
`nsm.validate`'s (`knowing`); here the draw and the answers directly.
"""

from __future__ import annotations

import unittest
from collections import Counter

from nsm.core import geography, known
from nsm.core.realize import Language


class Known(unittest.TestCase):
    def test_every_kind_is_drawn(self) -> None:
        kinds = Counter(r.kind for r in known.made())
        self.assertEqual(set(kinds), set(known.KINDS))
        for kind in ("capital", "capital_of", "continent", "language"):
            self.assertEqual(kinds[kind], len(geography.CAPITAL) * known.FACT_WORDINGS * 2, kind)
        self.assertEqual(kinds["elsewhere"], len(known.ELSEWHERE) * known.WORDINGS * 2)

    def test_every_wording_written_and_typed(self) -> None:
        asked = Counter((r.kind, r.key, r.typed) for r in known.made() if r.kind in known.FACTS)
        self.assertEqual(set(asked.values()), {known.FACT_WORDINGS})

    def test_each_record_once(self) -> None:
        texts = [t for _, t in known.records(Language.load("uk"))]
        self.assertEqual(len(texts), len(set(texts)))

    def test_checks_are_right_or_wrong_alike(self) -> None:
        checks = [r for r in known.made() if r.kind == "check"]
        right = sum(r.other == known.value(r.rel, r.key) for r in checks)
        self.assertEqual(len(checks), len(known.CHECKS) * len(geography.CAPITAL) * known.CHECK_WORDINGS)
        self.assertLess(abs(right / len(checks) - 0.5), 0.1)
        for r in checks:
            self.assertIn(r.other, known.values(r.rel))

    def test_follow_ups_ask_of_another_place(self) -> None:
        follows = [r for r in known.made() if r.kind == "follow"]
        self.assertEqual({r.rel for r in follows}, set(known.FACTS))
        for r in follows:
            self.assertNotEqual(r.key, r.other)
            self.assertIn(r.other, known.keys(r.rel))
            self.assertIn(r.then, ("", *known.THEN[r.rel]))
        self.assertTrue(any(r.then for r in follows) and not all(r.then for r in follows))

    def test_elsewhere_is_not_in_the_world(self) -> None:
        self.assertFalse(set(known.ELSEWHERE) & set(geography.CAPITAL))

    def test_answers(self) -> None:
        for code in ("en", "uk", "es", "pl"):
            lang = Language.load(code)
            for r, text in known.records(lang):
                lines = text.split("\n")
                self.assertEqual(len(lines), 2 * len(known.turns(lang, r)), text)
                for q, said in zip(lines[::2], lines[1::2]):
                    self.assertTrue(q.startswith("> ") and said.startswith("< "), text)
                    self.assertNotIn("{", text)
                    self.assertEqual(said[2:] in lang.known["dont_know"],
                                     r.kind in ("elsewhere", "now"), text)

    def test_records(self) -> None:
        uk = [t for _, t in known.records(Language.load("uk"))]
        self.assertIn("> Яке місто — столиця Польщі?\n< Варшава.", uk)
        self.assertIn("> яка столиця польщі\n< Варшава.", uk)
        self.assertIn("> Це правда, що Бразиліа — столиця Аргентини?\n< Ні, Буенос-Айрес.", uk)
        self.assertIn("> Скажи, яка столиця Аргентини.\n< Буенос-Айрес.\n> А США?\n< Вашингтон.\n"
                      "> А якою мовою там говорять?\n< Англійською.", uk)
        en = [t for _, t in known.records(Language.load("en"))]
        self.assertIn("> Is it true that Brasília is the capital of Argentina?\n< No, Buenos Aires is.", en)


if __name__ == "__main__":
    unittest.main()
