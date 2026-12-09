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

from nsm import concepts, release, validate
from nsm.core import kinds
from nsm.core.realize import Language


class Kinds(unittest.TestCase):
    def test_each_type_once(self):
        self.assertEqual(len(set(kinds.RECORDS)), len(kinds.RECORDS))
        self.assertLessEqual(set(kinds.ONE_PASS), set(kinds.RECORDS))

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


if __name__ == "__main__":
    unittest.main()
