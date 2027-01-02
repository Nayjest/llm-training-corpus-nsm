"""Loss gradients, question grouping and oracle isolation."""
import unittest

import torch

from experiments.paired_answers import calibrate, counts, examples, ledger, run
from nsm import booking, booking_text


class Pairs(unittest.TestCase):
    def test_ledger_at_the_end_of_each_line(self):
        sizes = set()
        for pair in booking.pairs(0, 12):
            for plan, (body, _) in zip(pair[2], booking_text.render("en", pair, 0), strict=True):
                path = booking.play(plan)
                lines = body.splitlines()
                event = 0
                steps = ledger.ledger(body)
                self.assertEqual(len(steps), len(lines) - 2)
                for i, (pos, free, waiting) in enumerate(steps, 2):
                    kind, _ = booking_text._read("en", ["dual", "extra", "begin", "apply",
                                                         "withdraw", "reduce", "release"], lines[i])
                    width = 2 if kind in ("dual", "extra") else 1
                    sizes.add(width)
                    event += width
                    self.assertEqual(pos, len(" ".join(lines[:i+1]).split()))
                    self.assertEqual((free, waiting), (path[event].free, len(path[event].wait)))
                self.assertEqual(event, len(plan.events))
        self.assertEqual(sizes, {1, 2})

    def test_count_controls(self):
        def pair(a, b):
            return [[run.BOS, i, y, run.EOS] for i, y in enumerate((a, b), 9)]

        same = [pair(3, 4), pair(4, 4), pair(7, 7)]
        changed = [pair(3, 4), pair(4, 4), pair(6, 8)]
        groups = [same, changed, changed]
        extra, repeat, shuffled = [counts.mix(groups, 0, mode) for mode in ("added", "repeat", "shuffled")]
        for arm in (extra, repeat, shuffled):
            self.assertEqual(list(map(len, arm)), [4, 6, 6])
            self.assertTrue(all(g[:4] == changed[0] + changed[1] for g in arm))
        self.assertEqual(extra[1][4:], changed[2])
        self.assertNotEqual(extra, shuffled)
        self.assertNotEqual(extra, repeat)
        self.assertEqual([[s[:-2] for s in g] for g in extra], [[s[:-2] for s in g] for g in shuffled])
        self.assertCountEqual([s[-2] for g in extra for s in g], [s[-2] for g in shuffled for s in g])

    def test_examples(self):
        data = examples.examples(steps=2, batch=4, seed=3, held=8)
        seen = set()
        for groups in data.values():
            self.assertEqual(len(groups), 8)
            for _, items in groups:
                a, b, c, d = items
                self.assertNotEqual(a[1], b[1])
                self.assertEqual(c[1], d[1])
                self.assertEqual(a[0].split("\n> ")[0], c[0].split("\n> ")[0])
                self.assertEqual(b[0].split("\n> ")[0], d[0].split("\n> ")[0])
                for prompt, label in items:
                    self.assertNotIn(prompt, seen)
                    seen.add(prompt)
                    actual, asked = calibrate.annotate(prompt, "control").split()[-2:]
                    self.assertEqual(actual == asked, bool(label))
                    self.assertEqual(calibrate.annotate(prompt, "question"), prompt + " " + asked)
                    self.assertEqual(calibrate.annotate(prompt, "state"), prompt + " " + actual)
        batches, _ = run.prepare(data)
        x, y, at = batches["train"][0]
        for i, j in enumerate(at):
            self.assertEqual(y[i, j + 1], run.EOS)
            self.assertTrue((y[i, j + 2:] == run.PAD).all())
            self.assertEqual(x[i, j + 1], y[i, j])

    def test_rank_and_stable_gradients(self):
        target = torch.tensor([[run.YES], [run.NO], [run.NO], [run.NO]])
        at = torch.zeros(4, dtype=torch.long)
        scores = torch.zeros(4, 1, 7)
        scores[2, 0, run.YES] = 2.
        scores.requires_grad_()

        def grad(arm):
            return torch.autograd.grad(run.objective(scores, target, at, arm), scores)[0][:, 0, run.YES]

        base = grad("base")
        rank, stable = grad("rank") - base, grad("stable") - base
        self.assertLess(rank[0], 0)
        self.assertGreater(rank[1], 0)
        self.assertEqual(rank[2:].abs().sum(), 0)
        self.assertEqual(stable[:2].abs().sum(), 0)
        self.assertGreater(stable[2], 0)
        self.assertLess(stable[3], 0)

    def test_weight_changes_only_answer_to_text_ratio(self):
        scores = torch.zeros(4, 3, 7, requires_grad=True)
        target = torch.tensor([[6, run.YES, run.EOS]] * 4)
        at = torch.ones(4, dtype=torch.long)
        grad = torch.autograd.grad(run.objective(scores, target, at, "weighted"), scores)[0]
        self.assertAlmostEqual(float(grad[0, 1, run.YES] / grad[0, 0, 6]), 8)
        self.assertEqual(grad[0, 0, 6], grad[0, 2, run.EOS])

    def test_control_rewires_groups(self):
        scores = torch.randn(8, 1, 7, generator=torch.Generator().manual_seed(7))
        y = torch.tensor([[run.YES], [run.NO], [run.NO], [run.NO]] * 2)
        at = torch.zeros(8, dtype=torch.long)
        self.assertNotEqual(run.objective(scores, y, at, "joint"),
                            run.objective(scores, y, at, "shuffled"))

    def test_inference_never_uses_the_gold_status(self):
        x, y, at = run.batch([([run.BOS, 6, 7], run.YES)] * 4)

        class Predictor(torch.nn.Module):
            def forward(self, ids):
                # The oracle state (7) would yield a perfect score. This model
                # guesses state 8 and consequently answers No instead.
                self.assert_no_oracle(ids)
                logits = torch.zeros(*ids.shape, 9)
                logits[:, 1, 8] = 1
                logits[:, 2, run.NO] = 1
                logits[:, 3, run.EOS] = 1
                return logits

            def assert_no_oracle(self, ids):
                assert 7 not in ids[:, 2]

        stats = run.measure(Predictor(), [(x, y, at)], predict=True)
        self.assertEqual(stats["exact"], 0)
        self.assertEqual(stats["status_right"], 0)
        self.assertTrue((x[:, 2] == 7).all())
