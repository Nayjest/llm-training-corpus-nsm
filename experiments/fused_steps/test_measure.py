"""Exercise both complete updates on CPU. The CUDA run checks the actual Triton kernel."""
import copy
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import torch

from training import train
from experiments.fused_steps import measure


def equation(x):
    g, u = x.chunk(2, dim=-1)
    return g*(.5*(1+torch.erf(g*0.7071067811865476)))*u


def setup():
    cfg = tomllib.loads(Path("training/configs/qwen3-s-c-e10.toml").read_text(encoding="utf-8"))
    cfg["train"]["batch"] = 2
    cfg["model"].update(hidden_size=64, heads=1, kv_heads=1, layers=2, context=16, ffn=104)
    net = train.build(cfg, 128, 0, 0)
    x = torch.randint(0, 128, (2, 16))
    mask = torch.ones_like(x, dtype=torch.bool)
    mask[-1, -3:] = False
    y = x[:, 1:].masked_fill(~mask[:, 1:], -100)
    info = dict(counts=[300]*10, chat_lr=.0001, eos=0, text=x, mask=mask, ids=x, targets=y)
    return cfg, net, info


class Steps(unittest.TestCase):
    def test_compare(self):
        cfg, net, meta = setup()
        arms = {"stock": measure.Arm(net, cfg, meta, False),
                "fused": measure.Arm(copy.deepcopy(net), cfg, meta, True)}
        with patch.object(measure.Fused, "apply", equation):
            for phase in ("text", "chat"):
                comparison = measure.check_step(arms, measure.inputs(meta, phase, "cpu"), phase)
                self.assertLess(comparison["grad_relative_l2"], 1e-5)
                self.assertEqual(comparison["targets"], 27)

    def test_update_matches_trainer(self):
        cfg, net, meta = setup()
        for phase in ("text", "chat"):
            stock = copy.deepcopy(net).train()
            arm = measure.Arm(copy.deepcopy(net), cfg, meta, False)
            opt = train.optimizer_of(stock, cfg["train"])
            x, y = measure.inputs(meta, phase, "cpu")
            if phase == "chat":
                with tempfile.TemporaryDirectory() as tmp, patch.object(
                        train, "chat_batches", return_value=[(x, y, .9)]):
                    steps, n = train.chat_phase(stock, opt, [], None, 0, 16, 0, 1, cfg["train"],
                                                lambda _: meta["chat_lr"], Path(tmp)/"m.jsonl", 0, 1, 0)
                    self.assertEqual((steps, n), (1, 27))
            else:
                for group in opt.param_groups:
                    group["lr"] = train.text_lr_at(0, 3000, cfg["train"], meta["counts"])
                loss, _ = train.text_loss(stock, stock.model, x, 2, 0, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(stock.parameters(), cfg["train"]["clip"])
                opt.step()
            arm.backward((x, y), phase, 0)
            arm.advance()
            for a, b in zip(arm.model.parameters(), stock.parameters(), strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_ratio(self):
        base = dict(seconds=1, targets=40, loss=1)
        fast = dict(base, seconds=.8)
        row = dict(stock=base, fused=fast)
        summary = measure.paired([row, row])
        self.assertAlmostEqual(summary["paired_time_pct"], -20)
        self.assertAlmostEqual(summary["paired_throughput_pct"], 25)
        self.assertEqual(summary["faster"], 2)


if __name__ == "__main__":
    unittest.main()
