"""python -m unittest nsm.test_draws

Fresh passes of the one-pass types (core/draws.py): outside `salted`, and
in `salted(0)`, a type draws the release's records; in `salted(n)` a type
that draws its records gives other ones, a type that enumerates its data
the same ones, and the type's check reads the pass it runs in, so a fresh
record is checked as a release record is.
"""

from __future__ import annotations

import unittest

from nsm import validate
from nsm.__main__ import build
from nsm.core import draws
from nsm.core.story import Library


def texts(kind: str, lang: str = "en") -> list[str]:
    return [i.plain or i.text for i in build([kind], lang, 0, 99, 0)]


class Salted(unittest.TestCase):
    def test_the_release_pass_is_pass_zero(self):
        release = texts("hello")
        with draws.salted(0):
            self.assertEqual(texts("hello"), release)
        self.assertEqual(draws.salt(), 0)

    def test_a_drawn_type_gives_new_records(self):
        release = set(texts("followup"))
        with draws.salted(1):
            self.assertEqual(draws.salt(), 1)
            fresh = texts("followup")
        self.assertEqual(len(fresh), len(release))
        self.assertGreater(len(set(fresh) - release), 0.9 * len(fresh))
        self.assertEqual(set(texts("followup")), release)      # the caches are the release's again

    def test_an_enumerated_type_gives_the_same(self):
        release = texts("clock")
        with draws.salted(2):
            self.assertEqual(texts("clock"), release)

    def test_a_fresh_pass_is_checked(self):
        library = Library.load()
        from nsm.core.realize import Language
        lang = Language.load("en")
        for kind in ("followup", "logic", "sequence"):
            with self.subTest(kind=kind), draws.salted(3):
                self.assertEqual(validate.CHECKS[kind](lang, library, 0), [])

    def test_a_pass_is_a_whole_number(self):
        for n in (-1, 1.5, "1"):
            with self.assertRaises(ValueError), draws.salted(n):
                pass


if __name__ == "__main__":
    unittest.main()
