"""The data mix a config may set: weights per record type, passes before
the first epoch, a fixed number of steps; and the per-type sums of an
evaluation.

    python -m unittest training.test_mix
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from training import data, evaluate
from training.train import step_counts


def rec(index: int, type_: str, size: int = 3, lang: str = "en") -> data.Record:
    return data.Record(lang, "train", index, f"text {index}", [100 * index + k + 1 for k in range(size)],
                       list(range(size)), type_)


class Mix(unittest.TestCase):
    def setUp(self):
        self.recs = [rec(0, "story"), rec(1, "symbolic"), rec(2, "story"), rec(3, "symbolic"), rec(4, "clock")]

    def test_no_weights_is_the_records_as_they_are(self):
        self.assertEqual(data.mixed(self.recs, {}), self.recs)

    def test_booking_counts_reach_the_answer_loss(self):
        from nsm import booking_release
        from training import tokenizer

        group = next(items for part, _, items in booking_release.groups("uk", 0)
                     if part == "train" and len(items) == 6)
        tok = tokenizer.load("bpe8k-de-en-es-fr-pl-uk-d0.36.0-chat-digits")
        counts = {i.text: i.type for i in group[4:]}
        records = data.encode(tok, "uk", "train", counts, list(counts))
        selected = data.mixed(data.fitting(data.training_sources(records, False), 512), {})
        self.assertEqual(len(selected), 2)
        for layout in ("corpus", "chat"):
            for record in selected:
                seqs, _, mask = data.packed([record], 512, data.eos_id(tok), 7, 0,
                                            tok, {layout: 1.0}, answer_only=True)
                reply = tok.decode(seqs[mask.bool()].tolist(), skip_special_tokens=True)
                self.assertEqual(reply.strip(), record.text.rsplit("\n< ", 1)[1])

    def test_weight_zero_leaves_a_type_out(self):
        got = data.mixed(self.recs, {"symbolic": 0})
        self.assertEqual([r.index for r in got], [0, 2, 4])

    def test_weight_repeats_a_type(self):
        got = data.mixed(self.recs, {"symbolic": 3})
        self.assertEqual([r.index for r in got].count(1), 3)
        self.assertEqual([r.index for r in got].count(3), 3)
        self.assertEqual([r.index for r in got].count(0), 1)
        self.assertEqual(len(got), 3 + 2 * 3)

    def test_first_passes(self):
        passes = data.first_passes(self.recs, {"symbolic": 2, "clock": 1})
        self.assertEqual([[r.index for r in p] for p in passes], [[1, 3, 4], [1, 3]])
        self.assertEqual(data.first_passes(self.recs, {}), [])

    def test_a_first_pass_has_its_own_order(self):
        recs = [rec(i, "symbolic", size=50) for i in range(40)]
        a, _ = data.packed(recs, 128, 0, 7, -1)
        b, _ = data.packed(recs, 128, 0, 7, -2)
        c, _ = data.packed(recs, 128, 0, 7, 0)
        self.assertFalse(np.array_equal(a.numpy(), b.numpy()))
        self.assertFalse(np.array_equal(a.numpy(), c.numpy()))
        again, _ = data.packed(recs, 128, 0, 7, -1)
        self.assertTrue(np.array_equal(a.numpy(), again.numpy()))


class Steps(unittest.TestCase):
    def test_epochs_without_steps(self):
        self.assertEqual(step_counts(lambda e: 100, 32, 3), [4, 4, 4])

    def test_steps_cut_the_last_epoch(self):
        counts = step_counts(lambda e: 100, 32, 3, steps=10)
        self.assertEqual(counts, [4, 4, 2])
        self.assertEqual(sum(counts), 10)

    def test_steps_add_epochs(self):
        counts = step_counts(lambda e: 64 if e else 96, 32, 1, steps=8)
        self.assertEqual(counts, [3, 2, 2, 1])

    def test_steps_on_an_epoch_boundary(self):
        self.assertEqual(step_counts(lambda e: 64, 32, 1, steps=4), [2, 2])


class TypeSums(unittest.TestCase):
    def test_sums_add_up_to_summarize(self):
        # two records with one answer each; the second answer is wrong
        texts = ["a b\n> q?\n< yes", "c d\n> q?\n< no"]
        recs = []
        for i, text in enumerate(texts):
            r = data.Record("en", "valid", i, text, [1, 2, 3, 4, 5], [0, 2, 4, 9, 11], "t" if i else "s")
            r.answers = [(4, 6, 2)]
            recs.append(r)
        scored = [(np.full(6, math.log(2)), np.array([True] * 6), np.zeros(6, dtype=int)),
                  (np.full(6, 2 * math.log(2)), np.array([True] * 5 + [False]), np.zeros(6, dtype=int))]
        sums = evaluate.type_sums({("en", "valid"): recs}, {("en", "valid"): scored})
        self.assertEqual(set(sums), {"valid/s", "valid/t"})
        s, t = sums["valid/s"], sums["valid/t"]
        self.assertEqual(s[:2], [4.0, 2.0])            # 4 text targets at 1 bit, 2 answer targets
        self.assertEqual(t[:2], [8.0, 4.0])
        self.assertEqual((s[4], s[5], t[4], t[5]), (1, 1, 1, 0))
        whole = evaluate.summarize(recs, scored)
        bits = s[0] + s[1] + t[0] + t[1]
        chars = s[2] + s[3] + t[2] + t[3]
        self.assertAlmostEqual(bits / chars, whole["bpc"])
        self.assertEqual(chars, whole["chars"])


if __name__ == "__main__":
    unittest.main()
