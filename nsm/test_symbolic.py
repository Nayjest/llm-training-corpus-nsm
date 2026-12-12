"""Symbolic records: every kind renders in every language, and its
answer is the one its question's own data gives (nsm.validate's
`symbolics` check over the same records).

    python -m unittest nsm.test_symbolic
"""

from __future__ import annotations

import unittest

from nsm import audit, validate
from nsm.core import symbolic
from nsm.core.realize import Language


class Symbolic(unittest.TestCase):
    def test_every_kind_renders_and_reads_back(self):
        for code in ("en", "uk", "es", "pl"):
            lang = Language.load(code)
            self.assertEqual(audit.symbolics(lang), [], code)
            self.assertEqual(validate.symbolics(lang), [], code)
            kinds = {r.kind for r, _t in symbolic.records(lang)}
            self.assertEqual(kinds, set(symbolic.KINDS), code)

    def test_the_same_problem_in_every_language(self):
        made = symbolic.made()
        for code in ("uk", "es", "pl"):
            lang = Language.load(code)
            for r, mine in zip(made, symbolic.records(lang)):
                self.assertEqual(r.kind, mine[0].kind)
                self.assertEqual(symbolic.compute(r), symbolic.compute(mine[0]))

    def test_categories_cover_the_kinds_in_order(self):
        cats = [symbolic.KINDS[k][0] for k in symbolic.KINDS]
        self.assertEqual(cats, sorted(cats, key=lambda c: ("sequences", "calc", "numbers", "brackets").index(c)))
        for cat in ("sequences", "calc", "numbers", "brackets"):
            levels = [v[1] for v in symbolic.KINDS.values() if v[0] == cat]
            self.assertEqual(levels, sorted(levels), cat)


if __name__ == "__main__":
    unittest.main()
