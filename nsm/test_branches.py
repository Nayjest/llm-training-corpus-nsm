"""Matched location questions on both outcomes of a native story switch."""
from dataclasses import replace
import unittest

from nsm import branches
from nsm.core import story
from nsm.core.contrast import journal
from nsm.core.contrast.surface import CODES
from nsm.core.contrast.world import Family
from nsm.core.realize import Language


class Branches(unittest.TestCase):
    def test_selection_reproduces_the_ordinary_cap(self):
        for i in range(8):
            full = branches.draw(0, i)
            ordinary = journal.scenes("false_belief", f"0/false_belief/{i}")
            for scene, regular in zip(full, ordinary, strict=True):
                self.assertEqual(scene.props, regular.props)
                self.assertEqual(story._fewer(scene, scene.questions), regular.questions)
            selected, reason = branches.select(full)
            self.assertIsNotNone(selected, reason)
            self.assertEqual([s.questions[0].yes for s in selected], [False, True])

    def test_wrong_object_ambiguous_question_and_inverted_truth(self):
        a, b = branches.draw(0, 0)
        q = branches.target(a)
        args = dict(q.about.args, theme=replace(q.about.arg("theme"), key="Y"))
        unrelated = replace(q, about=replace(q.about, args=args))
        self.assertIsNone(branches.target(replace(a, questions=[unrelated])))
        self.assertIsNone(branches.target(replace(a, questions=[q, q])))
        self.assertEqual(branches.target(replace(a, questions=[unrelated, q])), q)
        flipped = [replace(s, questions=[replace(branches.target(s), yes=not branches.target(s).yes)])
                   for s in (a, b)]
        self.assertEqual(branches.select(flipped), (None, "failed_replay"))

    def test_one_question_and_opposite_answers_in_every_language(self):
        selected, _ = branches.select(branches.draw(0, 0))
        for code in CODES:
            with self.subTest(code=code):
                members, reason = branches.render(Language.load(code), selected, "0/0")
                self.assertEqual(reason, "")
                a, b = members
                self.assertEqual(a["question"], b["question"])
                self.assertNotEqual(a["answer"], b["answer"])
                self.assertNotEqual(a["story"], b["story"])

    def test_export_is_whole_deterministic_and_keeps_journal_ownership(self):
        lang = Language.load("en")
        report, rows = branches.audit(lang, 0, 8, quota=2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(report["drawn"], len(rows) + sum(report["rejected"].values()))
        self.assertEqual(rows, branches.audit(lang, 0, 8, quota=2)[1])
        for row in rows:
            self.assertEqual(Family.from_record(row).key, journal.group("false_belief"))
            self.assertEqual(sorted(m["yes"] for m in row["members"]), [False, True])
        # Only the shorter side would fit. Never emit a singleton.
        limit = min(len(f"{m['story']}\n> {m['question']}\n< {m['answer']}")
                    for m in rows[0]["members"])
        report, rows = branches.audit(lang, 0, 1, max_chars=limit)
        self.assertEqual(rows, [])
        self.assertEqual(report["rejected"], {"too_long": 1})
