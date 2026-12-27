"""`nsm.diff`: a sample split into records by kind, and two samples compared.

    python -m unittest nsm.test_diff
"""

from __future__ import annotations

import argparse
import unittest

from nsm.diff import compare, part, records

SAMPLE = """\
— arithmetic, uk
> Скільки буде два і три?
< П'ять.

— talk, uk   [outside layer: дуже]
— Привіт, — сказав Іван.
— Привіт.

— talk, uk
Тарас прийшов.
"""


class Records(unittest.TestCase):
    def test_a_record_starts_with_its_kind_and_language(self) -> None:
        kinds = records(SAMPLE, "uk")
        self.assertEqual(list(kinds), ["arithmetic", "talk"])
        self.assertEqual(len(kinds["talk"]), 2)
        self.assertEqual(kinds["arithmetic"][0], "— arithmetic, uk\n> Скільки буде два і три?\n< П'ять.")

    def test_a_line_of_dialogue_is_not_a_record(self) -> None:
        self.assertIn("— Привіт, — сказав Іван.", records(SAMPLE, "uk")["talk"][0])

    def test_another_language_is_not_read(self) -> None:
        self.assertEqual(records(SAMPLE, "en"), {})


class Compare(unittest.TestCase):
    def test_new_gone_and_changed(self) -> None:
        base = {"a": ["1"], "b": ["2"], "c": ["3"]}
        here = {"a": ["1"], "b": ["2!"], "d": ["4"]}
        self.assertEqual(compare(base, here), {"new": ["d"], "gone": ["c"], "changed": ["b"]})

    def test_the_same(self) -> None:
        self.assertEqual(compare({"a": ["1"]}, {"a": ["1"]}), {"new": [], "gone": [], "changed": []})


class Shard(unittest.TestCase):
    def test_named_as_one_of_so_many(self) -> None:
        self.assertEqual(part("2/3"), (2, 3))
        for wrong in ("0/2", "3/2", "2", "a/b", ""):
            with self.assertRaises(argparse.ArgumentTypeError):
                part(wrong)


if __name__ == "__main__":
    unittest.main()
