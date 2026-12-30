"""A story alone, a question alone and their unordered words must all be balanced."""
from collections import Counter
from dataclasses import replace
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import patch

from nsm import branches
from nsm.core.realize import Language


def pair(name, i):
    return [branches.draw(name, order, f"0/{name}/{i}") for order in ("XY", "YX")]


class Branches(unittest.TestCase):
    def test_a_swap_changes_only_the_patients(self):
        for name in branches.SCENARIOS:
            left, right = pair(name, 0)
            branches.check([left, right])
            self.assertEqual(left.props[:-2], right.props[:-2])
            for a, b in zip(left.props[-2:], right.props[-2:]):
                self.assertNotEqual(a.arg("patient"), b.arg("patient"))
                self.assertEqual(replace(a, args=dict(a.args, patient=b.arg("patient"))), b)

    def test_replay_rejects_corruption_even_if_all_labels_still_flip(self):
        for name in branches.SCENARIOS:
            scenes = pair(name, 0)
            for scene in scenes:
                scene.questions = [replace(q, yes=not q.yes) for q in scene.questions]
            with self.assertRaisesRegex(ValueError, "invalid"):
                branches.check(scenes)

    def test_no_keyword_or_question_alone_can_separate_the_answers(self):
        for name in branches.SCENARIOS:
            for code in Language.available():
                with self.subTest(name=name, code=code):
                    lang = Language.load(code)
                    for i in range(10):
                        scenes = pair(name, i)
                        rendered, reason = branches.render(lang, scenes, f"0/{name}/{i}")
                        if not reason:
                            break
                    self.assertTrue(rendered, reason)
                    (a, left), (b, right) = rendered
                    self.assertNotEqual(a, b)
                    self.assertEqual(Counter(a.split()), Counter(b.split()))
                    self.assertEqual(len(dict(left)), 4)
                    self.assertEqual([q for q, _ in left], [q for q, _ in right])
                    for x, y in zip(left, right):
                        self.assertNotEqual(x[1], y[1])
                    for scene in scenes:
                        self.assertEqual(Counter(q.yes for q in scene.questions), {True: 2, False: 2})

    def test_one_long_prompt_excludes_the_whole_set(self):
        name = "put_and_take"
        lang = Language.load("en")
        sides, _ = branches.render(lang, pair(name, 0), f"0/{name}/0")
        sizes = [len(f"{s}\n> {q}\n< {a}") for s, turns in sides for q, a in turns]
        self.assertLess(min(sizes), max(sizes))
        report, cards = branches.audit(lang, name, 0, 1, max_chars=max(sizes) - 1)
        self.assertEqual(cards, [])
        self.assertEqual(report["rejected"], {"too_long": 1})

    def test_inspection_files_only_and_quota_is_bounded(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "inspection"
            argv = ["branches", "--lang", "en", "--each", "1", "--sets", "2", "--out", str(out)]
            with patch("sys.argv", argv), patch("builtins.print"), self.assertRaisesRegex(
                    SystemExit, "shortfall"):
                branches.main()
            self.assertEqual({p.name for p in out.iterdir()}, {"audit.json", "en.md"})
            self.assertNotIn('"split"', (out / "audit.json").read_text("utf8"))
