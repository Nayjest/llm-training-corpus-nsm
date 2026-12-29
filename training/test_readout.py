"""The 4XS readout changes training while preserving the trained architecture."""

import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from training import common, train
from training.model import build, export, load_model, logit_scale, scale_readout, sizes
from training.train import optimizer_of


def config(suffix=""):
    path = Path(__file__).parent / "configs" / f"qwen3-4xs{suffix}.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))


class Readout(unittest.TestCase):
    def test_only_the_multiplier_and_run_name_change(self):
        baseline, scaled = config(), config("-scale4")
        self.assertNotEqual(baseline["name"], scaled["name"])
        self.assertEqual(scaled["model"].pop("logit_scale"), 4)
        self.assertEqual(dict(scaled, name=baseline["name"]), baseline)
        self.assertEqual(logit_scale(baseline["model"]), 1)

    def test_invalid_scale(self):
        for value in (0, -1, float("inf"), float("nan"), True, "4"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "logit_scale"):
                logit_scale({"logit_scale": value})

    def test_training_matches_explicitly_scaled_logits(self):
        baseline = build(config(), 64, 0, 7)
        scaled = build(config("-scale4"), 64, 0, 7)
        self.assertEqual(sizes(scaled), sizes(baseline))
        torch.testing.assert_close(scaled.state_dict(), baseline.state_dict())
        ids = torch.tensor([[0, 5, 6, 8, 3, 2]])
        expected = 4 * baseline(ids, use_cache=False).logits
        torch.testing.assert_close(scaled(ids, use_cache=False).logits, expected)
        # Training projects a subset of positions directly through lm_head.
        keep = torch.tensor([True, False, True, True, False])
        hidden = scaled.model(ids, use_cache=False).last_hidden_state
        logits = scaled.lm_head(hidden[0, :-1][keep])
        target = ids[0, 1:][keep]
        torch.nn.functional.cross_entropy(logits, target).backward()
        torch.nn.functional.cross_entropy(expected[0, :-1][keep], target).backward()
        for p, q in zip(scaled.parameters(), baseline.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad)

    def test_export_resume_and_chat(self):
        cfg = config("-scale4")
        net = build(cfg, 64, 0, 5)
        opt = optimizer_of(net, cfg["train"])
        ids = torch.tensor([[0, 5, 6, 8, 3, 2]])
        net(ids, labels=ids, use_cache=False).loss.backward()
        opt.step()
        before = net.model.norm.weight.detach().clone()
        expected = net(ids).logits.detach()
        with tempfile.TemporaryDirectory() as d:
            for name in ("best", "final"):
                export(net, Path(d) / name)
                loaded = load_model(Path(d) / name)
                self.assertIs(loaded.lm_head.weight, loaded.model.embed_tokens.weight)
                torch.testing.assert_close(loaded.model.norm.weight, before * 4)
                torch.testing.assert_close(loaded(ids).logits, expected)
            scale_readout(loaded, cfg["model"], from_export=True)
            torch.testing.assert_close(loaded.model.norm.weight, before)
            torch.testing.assert_close(loaded(ids).logits, expected)
        torch.testing.assert_close(net.model.norm.weight, before)
        resumed = build(cfg, 64, 0, 0)
        resumed.load_state_dict(net.state_dict())
        torch.testing.assert_close(resumed(ids).logits, expected)

    def test_resume_rejects_a_different_scale_before_loading_weights(self):
        path = Path(__file__).parent / "configs" / "qwen3-4xs-scale4.toml"
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            old = config("-scale4")
            old["model"]["arch_version"] = common.arch_version(old["model"]["arch"])
            old["model"].pop("logit_scale")
            old["books"] = {"enabled": False}
            old.setdefault("chat", {})["instruction_rate"] = 0
            old["name"] = common.run_name(old)
            run = root / common.run_id(old["name"], "test", 0, date="date")
            run.mkdir()
            common.write_json(run / "run.json", {"status": "running", "config": old})
            (run / "last.pt").touch()
            with (patch("sys.argv", ["train", str(path), "--resume", "--cpu", "--no-books", "--instruction-rate", "0"]),
                  patch.object(train, "RUNS", root), patch.object(train, "CHECKPOINTS", root),
                  patch.object(common, "dataset", return_value={"version": "test"}),
                  patch.object(train.tokenizer, "for_config", return_value="test"),
                  patch.object(train.tokenizer, "load")):
                with self.assertRaisesRegex(SystemExit, "logit_scale changed"):
                    train.main()
