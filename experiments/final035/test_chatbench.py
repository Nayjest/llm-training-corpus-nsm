"""Run with CUDA_VISIBLE_DEVICES='' python -m unittest experiments.final035.test_chatbench."""

import json
import unittest
from unittest.mock import patch

import torch

from experiments.final035 import chatbench
from training import train
from training.test_value_gated import recipe


class ChatBenchTests(unittest.TestCase):
    def setUp(self):
        cfg = recipe()
        cfg["model"].update(layers=2, arch_version="2.1")
        self.t = dict(cfg["train"], batch=2)
        self.model = train.build(cfg, 97, 0, 7).eval()
        self.ids = torch.randint(0, 97, (24, 8))
        self.targets = self.ids[:, 1:].contiguous()
        self.targets[:, :2] = -100

    def run_bench(self, decoder):
        with patch.object(chatbench, "_STEPS", 2), patch.object(chatbench, "_WARMUP", 1):
            return chatbench.measure(self.model, decoder, self.ids, self.targets, self.t, 1e-4, 0)

    def test_paired_updates_and_restore(self):
        net = self.model
        net.model.layers[0].train()
        opt = train.optimizer_of(net, self.t)
        chatbench._backward(net, net.model, self.ids[:2], self.targets[:2], torch.device("cpu"))
        opt.step()
        params = list(net.parameters())
        original = [p.detach().clone() for p in params]
        grads = [p.grad for p in params]
        state = [opt.state[p]["exp_avg"].clone() for p in params]
        decoder = torch.compile(net.model, backend="eager", fullgraph=True, dynamic=False)
        rng = torch.get_rng_state()
        report = self.run_bench(decoder)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["tokens"], [2 * 2 * 5] * 6)
        self.assertLess(report["numeric"]["loss_abs"], 1e-5)
        self.assertLess(report["numeric"]["grad_rel_l2"], 1e-4)
        self.assertEqual(report["numeric"]["defer_max_end_loss_abs"], 0)
        self.assertFalse(net.training)
        self.assertTrue(net.model.layers[0].training)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        for p, q, grad, moment in zip(params, original, grads, state):
            self.assertTrue(torch.equal(p, q))
            self.assertIs(p.grad, grad)
            self.assertTrue(torch.equal(opt.state[p]["exp_avg"], moment))

    def test_restore_even_on_error(self):
        before = next(self.model.parameters()).detach().clone()
        rng = torch.get_rng_state()

        def fail(**kwargs):
            with torch.no_grad():
                next(self.model.parameters()).normal_()
            raise RuntimeError("decoder failed")

        with self.assertRaisesRegex(RuntimeError, "decoder failed"):
            self.run_bench(fail)
        self.assertFalse(self.model.training)
        self.assertTrue(torch.equal(next(self.model.parameters()), before))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_speedup_break_even_and_order(self):
        rounds = [dict(a=3., b=2.), dict(b=1., a=3.)]
        result = chatbench._compare(rounds, "a", "b", 3.)
        self.assertEqual(result["wins"], 2)
        self.assertEqual(result["median_pct"], 125.)
        self.assertEqual(result["earlier_pct"], 200.)
        self.assertEqual(result["later_pct"], 50.)
        self.assertEqual(result["break_even_steps"], 20)
        self.assertIsNone(chatbench._compare(rounds, "b", "a", 3.)["break_even_steps"])


if __name__ == "__main__":
    unittest.main()
