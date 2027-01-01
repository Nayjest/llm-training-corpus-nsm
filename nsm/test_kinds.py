"""python -m unittest nsm.test_kinds

The record types that are no story are listed once, in core/kinds.py,
and every list made from it has what it needs for each: the validator
a check, the concept count what a record says, the grammar a section,
and a one-pass type's module its records.
"""

from __future__ import annotations

import dataclasses
import importlib
import unittest
from unittest import mock

from nsm import concepts, release, validate
from nsm.__main__ import one_pass
from nsm.core import (about, game, geography, kinds, known, logic, mind, propername,
                      sequence, spelling, symbolic, translate)
from nsm.core.realize import Language


class Kinds(unittest.TestCase):
    def test_each_type_once(self):
        self.assertEqual(len(set(kinds.RECORDS)), len(kinds.RECORDS))
        self.assertLessEqual(set(kinds.ONE_PASS), set(kinds.RECORDS))
        self.assertFalse(set(kinds.GROUPED) & set(kinds.RECORDS))
        self.assertLessEqual(set(kinds.GROUPED), release.NOT_STORIES)

    def test_every_type_has_a_check(self):
        self.assertEqual(set(validate.CHECKS), set(kinds.RECORDS))
        self.assertEqual(validate.RECORDS, kinds.RECORDS)

    def test_every_type_has_a_grammar_section(self):
        fields = {f.name for f in dataclasses.fields(Language)}
        self.assertEqual([k for k in kinds.RECORDS if k not in fields], [])

    def test_every_one_pass_type_renders_and_says(self):
        self.assertEqual(set(concepts.IDS), set(kinds.ONE_PASS))
        for kind in kinds.ONE_PASS:
            module = importlib.import_module(f"nsm.core.{kind}")
            self.assertTrue(callable(getattr(module, "records", None)), kind)

    def test_the_release_builds_every_type(self):
        self.assertEqual(set(release.ONE_PASS) | {"talk"}, set(kinds.RECORDS))

    def test_sample_stops_before_the_next_record(self):
        lang = Language.load("en")
        for module in (symbolic, logic, game, spelling, about, geography, known, mind, sequence):
            kind = module.__name__.split(".")[-1]
            with self.subTest(kind=kind), mock.patch.object(module, "render", wraps=module.render) as render:
                sample = one_pass(kind, lang, 4)
                self.assertEqual(render.call_count, 4)
                self.assertEqual(len(sample), 4)

    def test_sample_crosses_from_scenes_to_words_in_order(self):
        lang = Language.load("en")
        with mock.patch.object(translate, "RECORDS", 3), mock.patch.object(translate, "WORDED", {"word": 2}):
            full = translate.told(lang) + translate.worded(lang)
            self.assertEqual(len(full), 5)
            for each in (0, 1, 3, 4, 5, 6):
                self.assertEqual(one_pass("translate", lang, each), full[:each or None])

    def test_name_sample_stops_after_crossing_a_kind_boundary(self):
        lang = Language.load("en")
        each = propername.RECORDS + 1
        with mock.patch.object(propername, "draw", wraps=propername.draw) as draw:
            sample = one_pass("propername", lang, each)
            self.assertEqual(draw.call_count, each)
        self.assertEqual(sample, propername.records(lang)[:each])


if __name__ == "__main__":
    unittest.main()
