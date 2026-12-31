"""python -m unittest training.test_structured_stream

The fresh `structured` records training reads (training/structured_stream.py)
and the sweep of `training.extend`, without a GPU: a record that shows a
hold-out, or that the release would put in valid or probe, never enters
training; an epoch's records depend on the seed and the epoch alone, and
two epochs share none; the replay, the answers by tag and the plateau rule.
"""

from __future__ import annotations

import unittest
from itertools import islice

import numpy as np

from training import extend, structured_stream
from training.data import Record


class Chars:
    """A tokenizer of characters, as `draw` reads one."""

    class Encoding:
        def __init__(self, text):
            self.ids = [ord(c) % 4096 for c in text]
            self.offsets = [(i, i + 1) for i in range(len(text))]

    def encode_batch(self, texts, add_special_tokens=False):
        return [self.Encoding(t) for t in texts]


class Draws(unittest.TestCase):
    def test_none_is_held_out_or_valid(self):
        from nsm import release
        from nsm.core import structured
        from nsm.core.corpus import Item
        held = structured_stream._held("en")
        drawn = list(islice(structured_stream.train_draws("en", 3), 600))
        for r, text in drawn:
            self.assertFalse(structured.holds_out(r))
            item = Item(type="structured", text=text, tags=r.tags, plain=text)
            self.assertEqual(release.split_of(item, held), "train", text)
        # the stream itself has records valid would hold: they are the ones left out
        fresh = [t for _, t in islice(structured.fresh(structured_stream._language("en"), 3), 600)]
        valid = [t for t in fresh if release.split_of(Item(type="structured", text=t, plain=t), held) != "train"]
        self.assertTrue(valid)
        self.assertFalse(set(valid) & {t for _, t in drawn})

    def test_records_or_tokens(self):
        recs = structured_stream.draw(Chars(), "uk", 0, 512, records=20)
        self.assertEqual(len(recs), 20)
        self.assertTrue(all(r.type == "structured" and r.size + 1 <= 512 and r.answers for r in recs))
        recs = structured_stream.draw(Chars(), "uk", 0, 512, tokens=5000)
        self.assertGreaterEqual(sum(r.size for r in recs), 5000)
        self.assertLess(sum(r.size for r in recs) - recs[-1].size, 5000)
        with self.assertRaises(ValueError):
            structured_stream.draw(Chars(), "uk", 0, 512)

    def test_a_short_context_leaves_long_records_out(self):
        recs = structured_stream.draw(Chars(), "en", 0, 200, records=10)
        self.assertTrue(all(r.size + 1 <= 200 for r in recs))


class Epochs(unittest.TestCase):
    def test_an_epoch_is_its_own_and_the_same_again(self):
        a = structured_stream.Stream(Chars(), ["en", "uk"], 512, 5, 0.1)
        b = structured_stream.Stream(Chars(), ["en", "uk"], 512, 5, 0.1)
        first = [r.text for r in a.epoch(0, 90_000)]
        self.assertEqual(first, [r.text for r in b.epoch(0, 90_000)])
        self.assertAlmostEqual(sum(r.size for r in a.epoch(0, 90_000)), 10_000, delta=1500)
        second = [r.text for r in a.epoch(1, 90_000)]
        self.assertFalse(set(first) & set(second))
        self.assertEqual({r.lang for r in a.epoch(1, 90_000)}, {"en", "uk"})
        self.assertEqual(a.drawn, {0: len(first), 1: len(second)})

    def test_a_share_and_languages_it_has(self):
        with self.assertRaises(ValueError):
            structured_stream.Stream(Chars(), ["en"], 512, 0, 1.0)
        self.assertEqual(structured_stream.Stream(Chars(), ["en", "uk"], 512, 0, 0.1).langs, ["en", "uk"])

    def test_a_config_without_it_has_none(self):
        from training.train import structured_stream_of
        self.assertIsNone(structured_stream_of({}, Chars(), 0, 512, ["en"]))
        self.assertEqual(structured_stream_of({"structured": {"share": 0.07}}, Chars(), 0, 512, ["en"]).share, 0.07)


class Release(unittest.TestCase):
    def test_the_release_split(self):
        found = structured_stream.release_split("pl")
        self.assertTrue(all(found[s] for s in ("train", "valid", "probe")))
        held = [tags for _, tags in found["probe"] if "structured:held" in tags]
        self.assertGreater(len(held), len(found["probe"]) // 2)
        self.assertFalse(any("structured:held" in tags for s in ("train", "valid") for _, tags in found[s]))


def rec(text: str, split: str, kind: str = "structured", answers=((0, 2, 1),)) -> Record:
    r = Record("uk", split, 0, text, [1, 2, 3, 4], [0, 1, 2, 3], kind)
    r.answers = list(answers)
    return r


class Sweep(unittest.TestCase):
    def test_replay_holds_the_tokens(self):
        texts = [str(i) for i in range(100)]
        picked = extend.replay_of(texts, 35, lambda i: 10, 0, "uk")
        self.assertEqual(len(picked), 4)
        self.assertEqual(picked, extend.replay_of(texts, 35, lambda i: 10, 0, "uk"))
        self.assertNotEqual(picked, extend.replay_of(texts, 35, lambda i: 10, 0, "en"))

    def test_answers_by_tag(self):
        block = "Файл:\n> Перетвори на JSON.\n< ```json\n{}\n```"
        line = "Файл:\n> Скільки?\n< Два."
        sets = {("uk", "structured-valid"): [rec(block, "structured-valid"), rec(line, "structured-valid")],
                ("uk", "valid"): [rec("Марта спить.\n> Хто спить?\n< Марта.", "valid", "story")]}
        ok = np.array([True, True, False, True])
        scored = {k: [(np.zeros(4), ok, None) for _ in v] for k, v in sets.items()}
        tags = {("uk", block): ("structured:convert", "to:json"), ("uk", line): ("structured:read",)}
        found = extend.structured_answers(sets, scored, tags)
        self.assertEqual([(f["split"], f["block"], f["right"]) for f in found],
                         [("valid", True, True), ("valid", False, True)])
        self.assertEqual(found[0]["tokens"], (2, 2))
        self.assertEqual(extend.tally(sets, scored)["valid/story"], {"answers": 1, "right": 1})

    def test_the_plateau_rule(self):
        # within two points of the best, or two standard errors where those are wider
        self.assertEqual(extend.plateau([(250, (0.40, 10_000)), (500, (0.79, 10_000)),
                                         (1000, (0.80, 10_000)), (2000, (0.81, 10_000))]), 500)
        self.assertEqual(extend.plateau([(250, (0.74, 100)), (500, (0.80, 100))]), 250)
        self.assertIsNone(extend.plateau([(250, None)]))

    def test_the_most_lost(self):
        before = {"valid/story": {"answers": 10, "right": 8}, "valid/math": {"answers": 10, "right": 5},
                  "probe/story": {"answers": 10, "right": 9}}
        after = {"valid/story": {"answers": 10, "right": 6}, "valid/math": {"answers": 10, "right": 5}}
        lost, kind = extend.drop(before, after)
        self.assertEqual(kind, "story")
        self.assertAlmostEqual(lost, 0.2)

    def test_an_id_of_its_own(self):
        rid = extend.run_id("qwen3-l-c-e10-vg2", 500, 0.5, 0, "0.35.0", 0)
        self.assertTrue(rid.endswith("_qwen3-l-c-e10-vg2-extend500_d0.35.0_s0"))
        self.assertIn("-replay0.3-draw2_", extend.run_id("x", 500, 0.3, 2, "0.35.0", 0))


if __name__ == "__main__":
    unittest.main()
