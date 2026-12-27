"""python -m unittest nsm.test_ci

CI runs `nsm.ci` in shards, each a job of its own. Whatever their
number, every step is in exactly one, and a test that reads the concept
cards is in the shard that draws them and starts after it.
"""

from __future__ import annotations

import argparse
import re
import threading
import unittest
from unittest import mock

from nsm import ci
from nsm.check import REPO, Step, modules


class Shards(unittest.TestCase):

    def test_every_step_is_in_exactly_one(self):
        found = ci.chosen()
        for n in (1, 2, 3, 5):
            shared = [step.name for i in range(1, n + 1) for step in ci.shard(found, i, n)]
            self.assertEqual(sorted(shared), sorted(step.name for step in found), n)
        names = {step.name for step in found}
        self.assertLessEqual({f"unittest {name}" for name in modules()}, names)
        self.assertLessEqual(set(ci.SECONDS), names)          # a step renamed or gone

    def test_the_readers_are_with_the_cards(self):
        for i in (1, 2):
            names = {step.name for step in ci.shard(ci.chosen(), i, 2)}
            for name in ci.READERS:
                self.assertEqual(f"unittest {name}" in names, ci.DRAW in names, name)

    def test_the_workflow_runs_every_shard(self):
        text = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        listed = [int(i) for i in re.search(r"shard: \[([\d, ]+)\]", text).group(1).split(",")]
        n = int(re.search(r"nsm\.ci --shard \$\{\{ matrix\.shard \}\}/(\d+)", text).group(1))
        self.assertEqual(listed, list(range(1, n + 1)))

    def test_a_shard_is_named_as_one_of_so_many(self):
        self.assertEqual(ci.part("2/3"), (2, 3))
        for wrong in ("0/2", "3/2", "2", "a/b", ""):
            with self.assertRaises(argparse.ArgumentTypeError):
                ci.part(wrong)


class Run(unittest.TestCase):

    def ran(self, found: list[Step], failing: tuple[str, ...] = ()) -> tuple[list[str], list[str]]:
        """The steps in the order they ended, and those that failed."""
        ended, lock = [], threading.Lock()

        def one(step: Step) -> bool:
            with lock:
                self.assertLessEqual(set(step.after), set(ended))
                ended.append(step.name)
            return step.name not in failing
        with mock.patch.object(ci, "one", one):
            return ended, ci.run(found, 2)

    def test_a_step_waits_for_the_one_it_reads(self):
        found = [Step("reads", [], after=("draws",)), Step("draws", []), Step("other", [])]
        ended, failed = self.ran(found)
        self.assertEqual(sorted(ended), ["draws", "other", "reads"])
        self.assertEqual(failed, [])

    def test_a_failed_step_is_told_and_stops_no_other(self):
        found = [Step("draws", []), Step("reads", [], after=("draws",)), Step("other", [])]
        ended, failed = self.ran(found, ("draws",))
        self.assertEqual(len(ended), 3)
        self.assertEqual(failed, ["draws"])


if __name__ == "__main__":
    unittest.main()
