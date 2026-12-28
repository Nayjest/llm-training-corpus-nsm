"""Run with python -m unittest experiments.fast_study.test_structural."""

from copy import deepcopy
from pathlib import Path
import tomllib
import unittest

import torch
import torch.nn.functional as F

from experiments.fast_study.model import build
from experiments.fast_study.structural import transform
from training.model import sizes
from training.train import optimizer_of


CONFIGS = Path(__file__).resolve().parents[2] / "training" / "configs"
ARMS = ("taper", "recursive", "factor", "shift", "gated")


def recipe(name="4xs"):
    return tomllib.loads((CONFIGS / f"qwen3-{name}.toml").read_text(encoding="utf-8"))


def small(seed=7):
    return build(recipe(), 256, 0, seed, "packed")


class StructuralTests(unittest.TestCase):
    @torch.no_grad()
    def test_all_sizes_within_budget(self):
        for size in ("4xs", "3xs", "2xs", "xs", "s-plain", "m", "l-c-e10"):
            cfg = recipe(size)
            vocab = cfg["data"]["vocab"]
            base = build(cfg, vocab, 0, 0, "packed")
            total = sizes(base)["total"]
            for arm in ARMS:
                with self.subTest(size=size, arm=arm):
                    model = transform(deepcopy(base), arm)
                    count = sizes(model)["total"]
                    self.assertLessEqual(count, total)
                    if arm in ("recursive", "taper", "shift"):
                        self.assertEqual(count, total)
                    if arm == "factor":
                        self.assertLess(total - count, 3 * cfg["model"]["hidden_size"])
                    self.assertIs(model.get_input_embeddings().weight, model.lm_head.weight)
                    ids = torch.tensor([[0, 7, 4]])
                    logits = model(ids, use_cache=False).logits
                    self.assertEqual(logits.shape, (1, 3, vocab))
                    self.assertTrue(torch.isfinite(logits).all())
                    prefix = model(ids[:, :-1], use_cache=True)
                    last = model(ids[:, -1:], use_cache=True, past_key_values=prefix.past_key_values)
                    torch.testing.assert_close(last.logits, logits[:, -1:])
                    del model

    def test_channels_and_repeated_parameters(self):
        base = small()
        tapered = transform(deepcopy(base), "taper")
        layers = tapered.model.layers
        self.assertEqual([b.down.in_features for b in layers], [288, 240, 144, 96])
        for before, after in zip(base.model.layers, layers, strict=True):
            self.assertTrue(torch.equal(before.qkv.weight, after.qkv.weight))
        for i in range(2):
            def joined(blocks):
                left, right = blocks[i], blocks[-1 - i]
                return (*left.gate_up.weight.chunk(2), left.down.weight.T,
                        *right.gate_up.weight.chunk(2), right.down.weight.T)
            before, after = joined(base.model.layers), joined(layers)
            n = layers[-1 - i].down.in_features
            for k in range(3):
                self.assertTrue(torch.equal(after[k], torch.cat([before[k], before[k + 3][n:]])))
                self.assertTrue(torch.equal(after[k + 3], before[k + 3][:n]))
        repeated = transform(base, "recursive")
        blocks = repeated.model.layers
        self.assertEqual(len(blocks), 6)
        self.assertIs(blocks[1], blocks[3])
        self.assertIs(blocks[2], blocks[4])
        self.assertEqual(repeated.config.num_hidden_layers, 6)

    def test_training_cache_and_reload(self):
        ids = torch.tensor([[0, 3, 5, 6, 9], [0, 0, 0, 7, 4]])
        mask = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]])
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = transform(small(), arm)
                optimizer = optimizer_of(model, recipe()["train"])
                x = model.model(ids, attention_mask=mask, use_cache=False).last_hidden_state
                keep = mask[:, 1:].bool()
                logits = model.lm_head(x[:, :-1][keep])
                loss = F.cross_entropy(logits, ids[:, 1:][keep])
                loss.backward()
                for name, p in model.named_parameters():
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
                optimizer.step()
                model.eval()
                with torch.no_grad():
                    full = model(ids, attention_mask=mask, use_cache=False).logits
                    prefix = model(ids[:, :-1], attention_mask=mask[:, :-1], use_cache=True)
                    kv = prefix.past_key_values
                    self.assertEqual(len(kv.layers), model.config.num_hidden_layers)
                    last = model(ids[:, -1:], attention_mask=mask, use_cache=True, past_key_values=kv)
                    torch.testing.assert_close(prefix.logits, full[:, :-1])
                    torch.testing.assert_close(last.logits, full[:, -1:])
                    unpadded = model(ids[1:, 2:], use_cache=False).logits
                    torch.testing.assert_close(unpadded, full[1:, 2:])
                    opts = dict(attention_mask=mask, max_new_tokens=3, do_sample=False)
                    cached = model.generate(ids, use_cache=True, **opts)
                    plain = model.generate(ids, use_cache=False, **opts)
                    torch.testing.assert_close(cached, plain)
                    rebuilt = transform(small(seed=15), arm).eval()
                    rebuilt.load_state_dict(model.state_dict(), strict=True)
                    torch.testing.assert_close(rebuilt(ids, attention_mask=mask, use_cache=False).logits, full)

    def test_guardrails(self):
        with self.assertRaises(ValueError):
            transform(small(), "missing")
        with self.assertRaises(ValueError):
            transform(transform(small(), "taper"), "factor")
        with self.assertRaises(ValueError):
            transform(build(recipe(), 256, 0, 3, "value1"), "shift")


if __name__ == "__main__":
    unittest.main()
