"""python -m unittest nsm.test_ci

CI runs `nsm.ci` in shards, each a job of its own. Whatever their
number, every step is in exactly one, and a test that reads the concept
cards is in the shard that draws them and starts after it.
"""

from __future__ import annotations

import re
import subprocess
import threading
import unittest
from unittest import mock

from nsm import ci
from nsm.check import REPO, Step, modules


class Changes(unittest.TestCase):
    def test_docs_alone_keep_examples_and_links(self):
        steps = ci.for_changes(["LICENSE", "LICENSE-DATA", "README.md", "docs/records.md"])
        self.assertCountEqual([s.args for s in steps],
                              [["unittest", "nsm.test_docs"], ["unittest", "explorer.test_coverage"]])
        self.assertFalse(any(s.after for s in steps))

    def test_bench_gets_its_own_checks(self):
        steps = ci.for_changes(["bench/README.md", "bench/cases/uk.yaml"])
        self.assertCountEqual([s.args for s in steps], [
            ["unittest", "nsm.test_docs"], ["unittest", "explorer.test_coverage"], ["bench.run", "--check"],
            ["unittest", "bench.test_run"], ["pyflakes", "bench"]])
        self.assertCountEqual([s.name for i in (1, 2) for s in ci.shard(steps, i, 2)],
                              [s.name for s in steps])

    def test_generated_and_unknown_paths_keep_the_full_suite(self):
        full = {s.name for s in ci.chosen()}
        for path in ("docs/concepts.md", "docs/img/levels.svg", "datasets/README.md",
                     "nsm/core/names.py", "explorer/app.py", ".github/workflows/ci.yml", "other"):
            chosen = {s.name for s in ci.for_changes(["README.md", "bench/run.py", path])}
            self.assertLessEqual(full | {"bench cases"}, chosen, path)
        self.assertEqual(full, {s.name for s in ci.for_changes([])})


class Shards(unittest.TestCase):

    def test_every_step_is_in_exactly_one(self):
        found = ci.chosen()
        for n in (1, 2, 3, 5):
            shared = [step.name for i in range(1, n + 1) for step in ci.shard(found, i, n)]
            self.assertEqual(sorted(shared), sorted(step.name for step in found), n)
        names = {step.name for step in found}
        tested = [name for step in found if step.args[0] == "unittest" for name in step.args[1:]]
        self.assertEqual(sorted(tested), modules())
        self.assertLessEqual(set(ci.SECONDS), names)          # a step renamed or gone

    def test_the_readers_are_with_the_cards(self):
        for i in (1, 2):
            names = {step.name for step in ci.shard(ci.chosen(), i, 2)}
            for name in ci.READERS:
                self.assertEqual(f"unittest {name}" in names, ci.DRAW in names, name)

    def test_the_workflows_run_every_shard(self):
        for workflow in ("ci", "output"):
            text = (REPO / ".github" / "workflows" / f"{workflow}.yml").read_text(encoding="utf-8")
            listed = [int(i) for i in re.search(r"shard: \[([\d, ]+)\]", text).group(1).split(",")]
            n = int(re.search(r"python -m nsm\..*--shard \$\{\{ matrix\.shard \}\}/(\d+)", text).group(1))
            self.assertEqual(listed, list(range(1, n + 1)), workflow)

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

    def test_only_generator_checks_overlap_checkout(self):
        started = threading.Event()
        fetched = threading.Event()

        def fetch():
            self.assertTrue(started.wait(timeout=5))
            fetched.set()

        def one(step):
            if step.name == "translations":
                started.set()
            else:
                self.assertTrue(fetched.is_set(), step.name)
            return True

        found = [Step("new", ["unittest", "nsm.test_something"]),
                 Step("translations", ["unittest", "nsm.test_translate"]),
                 Step(ci.DRAW, ["nsm.concepts"]), Step("docs", ["unittest", "nsm.test_docs"], after=(ci.DRAW,))]
        with mock.patch.object(ci, "fetch_datasets", fetch), mock.patch.object(ci, "one", one):
            self.assertEqual(ci.run(found, 1, sparse=True), [])

    def test_failed_checkout_stops_readers(self):
        error = subprocess.CalledProcessError(1, ["git", "sparse-checkout"])
        with mock.patch.object(ci, "fetch_datasets", side_effect=error), mock.patch.object(ci, "one") as run:
            with self.assertRaises(subprocess.CalledProcessError):
                ci.run(ci.for_changes(["README.md"]), 2, sparse=True)
            run.assert_not_called()

    def test_only_the_committed_edge_checks_wait_for_datasets(self):
        group = Step("prefixes", ["unittest", *ci.TOGETHER])
        self.assertTrue(ci.independent(group))
        self.assertFalse(ci.independent(Step("release", ["unittest", "nsm.test_release"])))
        self.assertFalse(ci.independent(Step("mixed", [*group.args, "nsm.test_chat"])))


if __name__ == "__main__":
    unittest.main()
