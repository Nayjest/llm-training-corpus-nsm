"""Offline checks for the text intervention and the shared optimizer state."""
import unittest

import torch

from training import train
from .run import fork_state, restore
from .schedule import CAP, Projection, lr_at, limit_at


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.counts = [7, 8, 8, 7, 8, 7, 8, 7, 8, 7]
        self.stop = sum(self.counts[:5])
        self.t = dict(lr=.001, warmup=3, decay=.2, min_lr=0.)

    def test_lr(self):
        for i in range(sum(self.counts)):
            base = train.lr_at(i, sum(self.counts), self.t)
            self.assertEqual(lr_at(i, self.counts, self.t, False), base)
            fast = lr_at(i, self.counts, self.t, True)
            if i < self.counts[0]:
                self.assertAlmostEqual(fast, base*1.2)
            elif i < self.stop:
                self.assertTrue(base < fast <= 1.2*base)
            else:
                self.assertEqual(fast, base)
        self.assertEqual(self.t["lr"], .001)

    def test_cap_uses_step_counts_and_holds_during_chat(self):
        with self.assertRaises(ValueError):
            limit_at(self.stop-1, self.counts, .9)
        limits = [limit_at(i, self.counts, .9) for i in range(self.stop, sum(self.counts)+2)]
        boundary = sum(self.counts[5:8])-1
        self.assertLess(limits[0], .9)
        self.assertTrue(all(x > y for x, y in zip(limits[:boundary], limits[1:])))
        self.assertTrue(all(x == CAP for x in limits[boundary:]))

    def test_restore_and_projection(self):
        model = torch.nn.ParameterList([torch.nn.Parameter(torch.tensor(v)) for v in (.7, .1)])
        opt = torch.optim.AdamW(model, lr=.002)
        def step():
            opt.zero_grad(set_to_none=True)
            (-model[0] - model[1]).backward()
            opt.step()

        step()
        saved = fork_state(model, opt)
        step()
        expected = [p.item() for p in model]
        restore(model, opt, saved)
        step()
        self.assertEqual([p.item() for p in model], expected)
        self.assertEqual(opt.state[model[0]]["step"].item(), 2)
        hook = opt.register_step_post_hook(Projection(list(model), self.counts))
        for _ in range(self.stop, sum(self.counts)+2):
            step()
        self.assertEqual(model[0].item(), CAP)
        self.assertLess(model[1].item(), CAP)
        hook.remove()
        step()
        self.assertGreater(model[0].item(), CAP)


if __name__ == "__main__":
    unittest.main()
