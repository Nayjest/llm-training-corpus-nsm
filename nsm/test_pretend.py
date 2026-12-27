"""python -m unittest nsm.test_pretend

A fact turned around in a game (core/pretend.py): the text gives a value
the world does not, the question about the text is answered with it,
and the turn to the world with the world's own; a language with no
`pretend` grammar has no such records, and the validator finds an answer
taken from the wrong source.
"""

from __future__ import annotations

import unittest
from unittest import mock

from nsm import validate
from nsm.core import known, pretend
from nsm.core.realize import Language


class Records(unittest.TestCase):
    def test_never_the_world_s_value(self):
        made = pretend.made()
        self.assertEqual(len(made), pretend.PER * sum(len(known.keys(rel)) for rel in pretend.RELS))
        self.assertTrue(all(r.fake != known.value(r.rel, r.key) for r in made))

    def test_both_sources_in_one_record(self):
        for code in ("uk", "en"):
            lang = Language.load(code)
            for r, text in pretend.records(lang)[:60]:
                lines = text.split("\n")
                self.assertEqual(lines[2], f"< {pretend.answered(lang, r.rel, r.fake)}")
                self.assertEqual(lines[4], f"< {known.said(lang, r.rel, r.key)}")
                self.assertNotEqual(lines[2], lines[4])

    def test_none_without_a_grammar(self):
        for code in Language.available():
            lang = Language.load(code)
            self.assertEqual(bool(pretend.records(lang)), bool(lang.pretend), code)


class Check(unittest.TestCase):
    def test_reads_every_record_back(self):
        self.assertEqual(validate.pretends(Language.load("uk")), [])

    def test_finds_the_world_answering_the_game(self):
        en = Language.load("en")
        made = pretend.records(en)[:20]
        swapped = []
        for r, text in made:
            lines = text.split("\n")
            lines[2], lines[4] = lines[4], lines[2]
            swapped.append((r, "\n".join(lines)))
        with mock.patch.object(pretend, "records", lambda lang: swapped):
            found = validate.pretends(en)
        self.assertEqual(len([f for f in found if "answered otherwise" in f]), len(made))


if __name__ == "__main__":
    unittest.main()
