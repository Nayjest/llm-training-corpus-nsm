"""Rotation contracts on a small pinned inventory and real packed tokens,
and where the pinned inventory comes from."""
from array import array
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from training import access, access_pool, common, data, tokenizer


class Sources(unittest.TestCase):
    """The pool is built at the release's tag, by this checkout's generator
    only without the tag or when the tag builds another, and never kept
    when it differs from the pin."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.object(common, "CHECKPOINTS", Path(tmp.name)))
        self.content = b'["train",true,0,"define","",[],"> Q?\\n< A."]\n'
        self.pin = dict(seed=0, sha256=hashlib.sha256(self.content).hexdigest(), records={"train": 1})
        self.other = (b"other\n", dict(self.pin, sha256=hashlib.sha256(b"other\n").hexdigest(),
                                        records={"train": 2}))

    def ensure(self, tag, checkout):
        with patch.object(access_pool, "released", return_value=tag and ("datasets-v9.9.9", *tag)), \
             patch("nsm.core.access.pool.build", side_effect=checkout):
            return access_pool.ensure("en", self.pin)

    def test_the_tag_first(self):
        path = self.ensure((self.content, self.pin), AssertionError("built by this checkout"))
        self.assertEqual(path.read_bytes(), self.content)
        self.assertEqual(self.ensure(None, AssertionError("cached")), path)

    def test_this_checkout_without_the_tag_or_when_it_differs(self):
        for tag in (None, self.other, (b"changed\n", self.pin)):
            with self.subTest(tag=tag):
                (common.CHECKPOINTS / "_access" / f"en-{self.pin['sha256']}.jsonl").unlink(missing_ok=True)
                path = self.ensure(tag, lambda code, seed: (self.content, self.pin))
                self.assertEqual(path.read_bytes(), self.content)

    def test_neither(self):
        with self.assertRaisesRegex(ValueError, r"datasets-v9\.9\.9 builds .*'train': 2.*this checkout"):
            self.ensure(self.other, lambda code, seed: self.other)
        self.assertEqual(list((common.CHECKPOINTS / "_access").iterdir()), [])


class ReleaseTag(unittest.TestCase):
    """A checkout without the cache rebuilds the current release's pool
    from its tag, however far its own generator has moved since (#560
    added five concepts and their questions). About a minute."""

    def test_the_tag_rebuilds_the_pin(self):
        stats = common.stats()
        tag = f"datasets-v{stats['version']}"
        if subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{tag}^{{commit}}"],
                          cwd=common.REPO, capture_output=True).returncode:
            self.skipTest(f"this checkout has no tag {tag}")
        pin = stats["languages"]["en"]["access_pool"]
        with TemporaryDirectory() as tmp, patch.object(common, "CHECKPOINTS", Path(tmp)), \
             patch("nsm.core.access.pool.build", side_effect=AssertionError(f"{tag} does not build its pin")):
            self.assertEqual(common.sha256(access_pool.ensure("en", pin)), pin["sha256"])


class Rotation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer.load("bpe8k-d0.23.0-chat-digits")
        cls.eos = data.eos_id(cls.tok)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        self.enterContext(patch.object(common, "CHECKPOINTS", folder))
        self.enterContext(patch.object(data, "CHECKPOINTS", folder))
        self.enterContext(patch.object(common, "records", return_value=["> Reserved?\n< No."]))
        self.enterContext(patch.object(access_pool, "released", return_value=None))
        self.fixed = [f"> Question {i}?\n< This answer is for question {i}." for i in range(24)]
        self.more = [f"> Meaning {i}?\n< It is a kind of thing." for i in range(40)]
        rows = [["train", False, 2, "list", "names", [], t] for t in self.fixed]
        rows += [["train", True, 3, "define", "things", [], t] for t in self.more]
        rows += [["train", True, 1, "list", "", [], f"> Question 1?\n< Another {i}."] for i in range(13)]
        rows += [["probe", False, 0, "list", "", [], "> Question 0?\n< A different answer."],
                 ["valid", True, 0, "apply", "", [], "> Held?\n< No."],
                 ["train", True, 0, "apply", "", [], "> Held?\n< Yes."],
                 ["train", True, 0, "apply", "", [], "> Reserved?\n< Yes."],
                 ["train", False, 0, "list", "", [], "> Excluded?\n< Yes."]]
        content = "".join(json.dumps(row) + "\n" for row in rows).encode()
        self.pin = dict(sha256=hashlib.sha256(content).hexdigest(), seed=0)
        with patch("nsm.core.access.pool.build", return_value=(content, self.pin)):
            self.path = access_pool.ensure("en", self.pin)
        self.fit = data.encode(self.tok, "en", "train", dict.fromkeys(self.fixed, "access"), self.fixed)
        self.layouts = dict(chat=.4, corpus=.4, plain=.2)

    def rotation(self, seed=3):
        return access.Rotation("en", self.pin, self.fit, self.tok, 128, seed, self.layouts)

    def test_inventory_and_replay(self):
        plan = self.rotation()
        plan.epoch(9)
        seen = set()
        for e, rows in enumerate(plan.epochs):
            self.assertEqual(len(rows), len({access.prompt(r.text) for r in rows}))
            self.assertFalse(any(data.layout_of(r, 3, e, self.layouts) == "plain" for r in rows))
            seen.update(r.text for r in rows)
            seqs, _ = data.packed(rows, 128, self.eos, 3, e, self.tok, self.layouts)
            report = plan.meta["epochs"][e]
            self.assertEqual(int((seqs >= 0).sum()) - len(seqs), report["tokens"])
            self.assertLessEqual(report["tokens"], report["budget"])
            self.assertGreater(len(rows), report["mandatory"])
        self.assertTrue(set(self.fixed[1:] + self.more) <= seen)
        self.assertFalse({"> Question 0?", "> Excluded?", "> Held?", "> Reserved?"} &
                         {access.prompt(t) for t in seen})
        self.assertEqual(sum("Another" in t for t in seen), 9)
        plan.epoch(19)
        self.assertEqual(len({r.text for rows in plan.epochs for r in rows if "Another" in r.text}), 13)

    def test_seek_resume_and_seed(self):
        plan = self.rotation()
        first = plan.epoch(0)
        plan.epoch(12)
        resumed = self.rotation()
        resumed.epoch(12)
        self.assertEqual(plan.report(13), resumed.report(13))
        self.assertEqual(len(resumed.report(3)["epochs"]), 3)
        self.assertNotEqual(first, self.rotation(17).epoch(0))
        for e in (0, 5, 12):
            def packed(r):
                return data.packed(r.epoch(e), 128, self.eos, 3, e, self.tok, self.layouts)[0]
            self.assertTrue(torch.equal(packed(plan), packed(resumed)))

    def test_no_silent_truncation_or_stale_cache(self):
        plan = self.rotation()
        plan.context = 8
        with self.assertRaisesRegex(ValueError, "context"):
            plan.epoch(0)
        self.path.write_bytes(b"bad")
        with patch("nsm.core.access.pool.build", return_value=(b"changed", {})):
            with self.assertRaisesRegex(ValueError, "differs"):
                self.rotation()

    def test_compatibility_and_control(self):
        settings = {"languages": ["en"]}
        with patch.object(common, "stats", return_value={"languages": {"en": {}}}):
            self.assertFalse(access_pool.pins(settings))
        with patch.object(common, "stats", return_value={"languages": {"en": {"access_pool": self.pin}}}):
            self.assertEqual(access_pool.pins(settings), {"en": self.pin})
            self.assertFalse(access_pool.pins(dict(settings, access_rotation=False)))
            self.assertFalse(access_pool.pins(dict(settings, weights={"access": 0})))
            with self.assertRaises(ValueError):
                access_pool.pins(dict(settings, access_rotation="false"))
        cfg = {"name": "tiny", "books": {"enabled": False}}
        self.assertNotEqual(common.run_name(cfg), common.run_name(dict(cfg, data={"access_rotation": False})))

    def test_books_leave_variable_access_rows_intact(self):
        regular = [data.Record("en", "train", i, "", [1] * 6, []) for i in range(100)]
        chunks = [data.Chunk("en", "book", str(i), array("I", [2] * 6), 0, str(i)) for i in range(60)]

        def epoch(e):
            return regular + [data.Record("en", "access", i, "", [3] * 6, []) for i in range(5 + e)]

        for mode in ("mixed", "ordered", "books_first"):
            cfg = dict(schedule=mode, share=.15, fixed_rows=True, min_passes=0)
            schedule = data.BookSchedule(epoch(0), chunks, cfg, 3, 8, 7, None, None, epoch_records=epoch)
            self.assertGreater(schedule.meta["draws"], 0)
            for e in range(3):
                seqs, _ = schedule.packed(epoch(e), 8, 0, 7, e, None, None)
                self.assertEqual(len(seqs), schedule.count(e))
                self.assertEqual(int((seqs == 3).sum()), (5 + e) * 6)
