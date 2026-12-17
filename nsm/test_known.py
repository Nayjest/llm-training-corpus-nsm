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
            self.assertEqual(kinds[kind], len(geography.CAPITAL) * known.FACT_WORDINGS, kind)
        self.assertEqual(kinds["elsewhere"], len(known.ELSEWHERE) * known.WORDINGS)

    def test_each_fact_in_another_wording(self) -> None:
        lang = Language.load("uk")
        asked = [known.ask(lang, r) for r in known.made()]
        self.assertEqual(len(asked), len(set(asked)))

    def test_elsewhere_is_not_in_the_world(self) -> None:
        self.assertFalse(set(known.ELSEWHERE) & set(geography.CAPITAL))

    def test_answers(self) -> None:
        for code in ("en", "uk", "es", "pl"):
            lang = Language.load(code)
            texts = dict((r, t) for r, t in known.records(lang))
            for r, text in texts.items():
                question, said = text.split("\n")
                self.assertTrue(question.startswith("> ") and said.startswith("< "), text)
                self.assertNotIn("{", text)
                if r.kind in ("elsewhere", "now"):
                    self.assertIn(said[2:], lang.known["dont_know"])
                else:
                    self.assertNotIn(said[2:], lang.known["dont_know"])
            uk = Language.load("uk")
            self.assertIn("> Яке місто — столиця Польщі?\n< Варшава.", [t for _, t in known.records(uk)])
        self.assertIn("> яка столиця польщі\n< Варшава.", [t for _, t in known.records(uk)])


if __name__ == "__main__":
    unittest.main()
