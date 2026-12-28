"""python -m unittest nsm.test_pretend

A fact turned around in a game (core/pretend.py): the text gives a value
the world does not, the question about the text is answered with it,
and the turn to the world with the world's own; so with a thing of the
science world and with a pet named as a capital. A language with no
`pretend` grammar has no such records, and the validator finds an answer
taken from the wrong source.
"""

from __future__ import annotations

import unittest
from unittest import mock

from nsm import validate
from nsm.core import known, pretend, science
from nsm.core.realize import Language


class Records(unittest.TestCase):
    def test_never_the_world_s_value(self):
        made = [r for r in pretend.made() if pretend.family(r) == "geography"]
        self.assertEqual(len(made), pretend.PER * sum(len(known.keys(rel)) for rel in pretend.RELS))
        self.assertTrue(all(r.fake != known.value(r.rel, r.key) for r in made))

    def test_science_mostly_against_the_world(self):
        made = [r for r in pretend.made() if pretend.family(r) == "science"]
        self.assertEqual(len(made), pretend.PER_SCIENCE * len(pretend.science_facts()))
        same = [r for r in made if pretend.world_holds(r.key, r.rel) == (r.fake == "yes")]
        self.assertEqual(len(same), pretend.SAME * len(pretend.science_facts()))
        self.assertTrue(all(r.asked in (r.rel, science.OPPOSITE.get(r.rel)) for r in made))
        self.assertFalse({(r.key, r.rel) for r in made} & set(pretend.HELD_FACTS))

    def test_science_answers_from_both_sources(self):
        lang = Language.load("en")
        for r, text in pretend.records(lang):
            if pretend.family(r) != "science":
                continue
            lines = text.split("\n")
            says = (r.fake == "yes") == (r.asked == r.rel)
            self.assertEqual(lines[2], "< " + ("Yes." if says else "No."))
            self.assertTrue(lines[4].startswith("< " + ("Yes" if pretend.world_holds(r.key, r.asked) else "No")), text)

    def test_a_named_pet_is_where_the_text_puts_it(self):
        lang = Language.load("uk")
        named = [(r, text) for r, text in pretend.records(lang) if pretend.family(r) == pretend.NAMED]
        self.assertEqual(len(named), pretend.PER_NAMED * len(pretend.named_keys()))
        self.assertFalse({r.key for r, _ in named} & set(pretend.HELD_NAMES))
        for r, text in named:
            lines = text.split("\n")
            self.assertIn(lines[2][2:-1].lower(), lines[0].lower())
            self.assertEqual(lines[4], f"< {known.said(lang, 'continent', r.key)}")

    def test_both_sources_in_one_record(self):
        for code in ("uk", "en"):
            lang = Language.load(code)
            for r, text in pretend.records(lang)[:60]:
                self.assertEqual(pretend.family(r), "geography")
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

    def test_finds_the_wrong_source_beyond_geography(self):
        uk = Language.load("uk")
        made = [(r, text) for r, text in pretend.records(uk) if pretend.family(r) != "geography"][::10]
        swapped = []
        for r, text in made:
            lines = text.split("\n")
            lines[2], lines[4] = lines[4], lines[2]
            swapped.append((r, "\n".join(lines)))
        with mock.patch.object(pretend, "records", lambda lang: swapped):
            found = validate.pretends(uk)
        self.assertEqual(len({f.split(": ")[0] for f in found}), len(made))


if __name__ == "__main__":
    unittest.main()
