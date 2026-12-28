"""`nsm.diff`: a sample split into records by kind, and two samples compared.

    python -m unittest nsm.test_diff
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nsm import diff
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


class Samples(unittest.TestCase):
    def run_diff(self, folder, sample):
        def extract(sha, root):
            for code in ("de", "en", "uk"):
                (root / "nsm" / "langs" / code).mkdir(parents=True)

        args = ["nsm.diff", "--lang", "de,en,uk", "--workers", "6", "--out", folder]
        with (
            mock.patch.object(sys, "argv", args),
            mock.patch.object(diff, "commit", return_value="abc"),
            mock.patch.object(diff, "extract", extract),
            mock.patch.object(diff, "sample", sample),
            contextlib.redirect_stdout(io.StringIO()) as report,
            self.assertRaises(SystemExit) as stopped,
        ):
            diff.main()
        return stopped.exception.code, report.getvalue()

    def test_only_the_changed_language_gets_a_diff(self):
        def sample(root, code, each):
            answer = "new" if root == diff.REPO and code == "en" else "old"
            return f"— word, {code}\n{answer}\n"

        with tempfile.TemporaryDirectory() as folder:
            status, report = self.run_diff(folder, sample)
            self.assertEqual(status, 1)
            self.assertIn("en: 1 of 1 kinds differ", report)
            self.assertEqual([p.name for p in Path(folder).glob("*.diff")], ["en.diff"])
            self.assertIn("-old\n+new\n", (Path(folder) / "en.diff").read_text("utf-8"))
            self.assertEqual(len(list(Path(folder).glob("*.txt"))), 6)

    def test_a_failed_sample_takes_precedence_over_a_difference(self):
        def sample(root, code, each):
            if code == "de" and root != diff.REPO:
                return None
            return f"— word, {code}\n{root == diff.REPO}\n"

        with tempfile.TemporaryDirectory() as folder:
            status, report = self.run_diff(folder, sample)
            self.assertEqual(status, 2)
            self.assertIn("de: fails at the base", report)
            self.assertIn("uk: 1 of 1 kinds differ", report)


if __name__ == "__main__":
    unittest.main()
