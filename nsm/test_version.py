"""python -m unittest nsm.test_version

The datasets have a version: the newest heading of their changelog, which
the release writes into `stats.json` with the sha256 of every file. A
change to `datasets/` moves it far enough: a minor step when a record
changes, a patch when only the metadata does. A code pull request comes
before its release (NSM_RELEASE_PENDING=1), so the committed datasets
are checked against the changelog only when the release is not pending.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from nsm import release, version

RELEASE_PENDING = os.environ.get("NSM_RELEASE_PENDING") == "1"
CHANGELOG = """# Changelog

Text that names 9.9.9 is not a heading.

## 0.2.0 — 2026-12-20

Something changed.

## 0.1.0 — 2026-12-10
"""


class Changelog(unittest.TestCase):

    def test_newest_heading(self):
        self.assertEqual(version.versions(CHANGELOG), ["0.2.0", "0.1.0"])
        self.assertEqual(version.newest(CHANGELOG), "0.2.0")
        with self.assertRaises(SystemExit):
            version.newest("# Changelog\n\nnothing yet\n")

    def test_each_version_one_step_after_the_last(self):
        listed = version.versions(version.CHANGELOG.read_text(encoding="utf-8"))
        self.assertTrue(listed)
        for new, old in zip(listed, listed[1:]):
            self.assertIsNotNone(version.bump(old, new), f"{old} → {new}")


class Bumps(unittest.TestCase):

    def test_steps(self):
        self.assertEqual(version.bump("0.1.0", "0.1.1"), "patch")
        self.assertEqual(version.bump("0.1.3", "0.2.0"), "minor")
        self.assertEqual(version.bump("0.4.2", "1.0.0"), "major")

    def test_not_steps(self):
        for new in ("0.1.0", "0.0.9", "0.1.2", "0.3.0", "0.2.1", "1.1.0", "1.0.1"):
            self.assertIsNone(version.bump("0.1.0", new), new)

    def test_following(self):
        self.assertEqual(version.following("0.1.3", "patch"), "0.1.4")
        self.assertEqual(version.following("0.1.3", "minor"), "0.2.0")
        self.assertEqual(version.following("0.1.3", "major"), "1.0.0")

    def test_needed(self):
        self.assertIsNone(version.needed([]))
        self.assertIsNone(version.needed(["CHANGELOG.md"]))
        self.assertEqual(version.needed(["stats.json", "README.md", "CHANGELOG.md"]), "patch")
        self.assertEqual(version.needed(["stats.json", "uk/train.txt"]), "minor")
        self.assertEqual(version.needed(["en/sample.yaml"]), "minor")


class Problems(unittest.TestCase):

    def test_datasets_left_alone(self):
        self.assertEqual(version.problems([], "0.1.0", "0.1.0", "0.1.0"), [])

    def test_the_first_version(self):
        # the changelog comes before the first release, which has no version to step from
        self.assertEqual(version.problems(["CHANGELOG.md"], None, None, "0.1.0"), [])
        self.assertEqual(version.problems(["stats.json", "README.md"], None, "0.1.0", "0.1.0"), [])

    def test_a_release_with_its_version(self):
        changed = ["CHANGELOG.md", "stats.json", "en/train.txt"]
        self.assertEqual(version.problems(changed, "0.1.0", "0.2.0", "0.2.0"), [])
        self.assertEqual(version.problems(changed, "0.1.0", "1.0.0", "1.0.0"), [])
        self.assertEqual(version.problems(["stats.json"], "0.1.0", "0.1.1", "0.1.1"), [])

    def test_a_release_without_a_new_version(self):
        found = version.problems(["en/train.txt", "stats.json"], "0.1.0", "0.1.0", "0.1.0")
        self.assertEqual(len(found), 1)
        self.assertIn("0.2.0", found[0])

    def test_a_patch_is_too_small_for_a_record(self):
        found = version.problems(["uk/valid.txt", "stats.json"], "0.1.0", "0.1.1", "0.1.1")
        self.assertEqual(len(found), 1)
        self.assertIn("0.2.0 at least", found[0])

    def test_a_release_behind_its_changelog(self):
        found = version.problems(["en/train.txt", "stats.json"], "0.1.0", "0.1.0", "0.2.0")
        self.assertIn("run python -m nsm.release", found[0])

    def test_a_changelog_without_its_release(self):
        found = version.problems(["CHANGELOG.md"], "0.1.0", "0.1.0", "0.2.0")
        self.assertIn("run python -m nsm.release", found[0])

    def test_no_changelog(self):
        self.assertEqual(len(version.problems(["en/train.txt"], "0.1.0", "0.2.0", None)), 1)


class Release(unittest.TestCase):

    def test_checksums_of_the_language_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for lang in ("uk", "en"):
                (folder / lang).mkdir()
                (folder / lang / "train.txt").write_bytes(b"abc")
            (folder / "stats.json").write_text("{}")
            found = version.checksums(["uk", "en"], folder)
        self.assertEqual(list(found), ["en/train.txt", "uk/train.txt"])
        self.assertEqual(found["en/train.txt"],
                         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

    def test_readme_names_the_version(self):
        stats = json.loads((release.OUT / "stats.json").read_text(encoding="utf-8"))
        stats["version"] = "0.1.0"
        self.assertIn("Version **0.1.0**", release.dataset_readme(stats))


@unittest.skipIf(RELEASE_PENDING, "the release comes in a pull request of its own")
class Committed(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.stats = json.loads((release.OUT / "stats.json").read_text(encoding="utf-8"))

    def test_the_changelog_version(self):
        self.assertEqual(self.stats.get("version"), version.newest())

    def test_the_bytes(self):
        self.assertEqual(self.stats.get("sha256"), version.checksums(self.stats["languages"]))


if __name__ == "__main__":
    unittest.main()
