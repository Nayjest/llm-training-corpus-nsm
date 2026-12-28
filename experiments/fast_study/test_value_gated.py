"""Run with python -m unittest experiments.fast_study.test_value_gated."""

import unittest

import torch
import torch.nn.functional as F

from experiments.fast_study.model import build
from experiments.fast_study.structural import transform
from experiments.fast_study.test_structural import recipe
from training.model import build as production_model
from training.train import optimizer_of


def candidate(seed=7):
    return transform(build(recipe(), 256, 0, seed, "value1"), "value_gated")


class ValueGatedTests(unittest.TestCase):
    def test_production_matches_the_measured_candidate(self):
        # Also compare gradients through the shared value tensor and per-head gates.
        for size in ("4xs", "s-c-e10", "m-c-e10", "l-c-e10"):
            with self.subTest(size=size):
                cfg = recipe(size)
                actual = production_model(cfg, 256, 0, 7)
                study = transform(build(cfg, 256, 0, 7, "value1"), "value_gated")
                torch.testing.assert_close(actual.state_dict(), study.state_dict(), rtol=0, atol=0)
                ids = torch.tensor([[0, 3, 10, 4, 8]])
                if size == "4xs":
                    for model in (actual, study):
                        opt = optimizer_of(model, cfg["train"])
                        model(ids, labels=ids, use_cache=False).loss.backward()
                        opt.step()
                    torch.testing.assert_close(actual.state_dict(), study.state_dict(), rtol=0, atol=0)
                with torch.no_grad():
                    torch.testing.assert_close(actual(ids, use_cache=False).logits,
                                               study(ids, use_cache=False).logits, rtol=0, atol=0)
                del actual, study

    @torch.no_grad()
    def test_native_budget_and_alignment(self):
        for size in ("4xs", "3xs", "2xs", "xs", "s-c-e10", "m-c-e10", "l-c-e10"):
            with self.subTest(size=size):
                cfg = recipe(size)
                m, vocab = cfg["model"], cfg["data"]["vocab"]
                d, n, heads = m["hidden_size"], m["layers"], m["heads"]
                native = sum(p.numel() for p in build(cfg, vocab, 0, 0, "q").parameters())
                model = transform(build(cfg, vocab, 0, 0, "value1"), "value_gated")
                layers = model.model.layers
                width = layers[-1].block.down.in_features
                self.assertGreater(width, 0)
                self.assertEqual(width % 8, 0)
                self.assertEqual(layers[-1].block.gate_up.out_features, 2 * width)
                self.assertIsNone(layers[0].mix)
                self.assertEqual([b.mix.item() for b in layers[1:]], [.5] * (n - 1))
                self.assertTrue(all(b.gate.shape == (heads, d) for b in layers))
                actual = sum(p.numel() for p in model.parameters())
                self.assertEqual(actual, native + n * heads * d + n - 1 - 3 * d * (m["ffn"] - width))
                self.assertLessEqual(actual, native)
                self.assertLess(native - actual, 24 * d)
                self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
                del layers, model

    @torch.no_grad()
    def test_unit_gates_and_value_path(self):
        ids = torch.tensor([[0, 7, 9, 3]])
        net = candidate().eval()
        # With unit gates the result matches Value with the trimmed neurons silenced.
        ref = build(recipe(), 256, 0, 7, "value1").eval()
        width = net.model.layers[-1].block.down.in_features
        ref.model.layers[-1].down.weight[:, width:].zero_()
        actual = net(ids, use_cache=False).logits
        torch.testing.assert_close(actual, ref(ids, use_cache=False).logits)
        # On 4XS both gated variants have the same final width.
        plain = transform(build(recipe(), 256, 0, 7, "packed"), "gated").eval()
        for layer in net.model.layers[1:]:
            layer.mix.zero_()
        unmixed = net(ids, use_cache=False).logits
        self.assertFalse(torch.allclose(actual, unmixed))
        torch.testing.assert_close(unmixed, plain(ids, use_cache=False).logits)

    def test_update_cache_and_round_trip(self):
        model = candidate()
        opt = optimizer_of(model, recipe()["train"])
        ids = torch.tensor([[0, 7, 9, 3, 5], [0, 0, 0, 8, 7]])
        mask = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]])
        h = model.model(ids, attention_mask=mask, use_cache=False).last_hidden_state
        keep = mask[:, 1:].bool()
        F.cross_entropy(model.lm_head(h[:, :-1][keep]), ids[:, 1:][keep]).backward()
        for layer in model.model.layers:
            for p in (layer.gate, layer.mix):
                if p is None:
                    continue
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(p.grad.abs().sum().item(), 0.)
        opt.step()
        model.eval()
        with torch.no_grad():
            full = model(ids, attention_mask=mask, use_cache=False).logits
            prefix = model(ids[:, :-1], attention_mask=mask[:, :-1], use_cache=True)
            last = model(ids[:, -1:], attention_mask=mask, past_key_values=prefix.past_key_values, use_cache=True)
            torch.testing.assert_close(last.logits, full[:, -1:])
            opts = dict(attention_mask=mask, max_new_tokens=3, do_sample=False)
            torch.testing.assert_close(model.generate(ids, use_cache=True, **opts),
                                       model.generate(ids, use_cache=False, **opts))
            rebuilt = candidate(seed=9).eval()
            rebuilt.load_state_dict(model.state_dict(), strict=True)
            torch.testing.assert_close(rebuilt(ids, attention_mask=mask, use_cache=False).logits, full)

    def test_requires_fresh_value1(self):
        for arm in ("packed", "value"):
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                transform(build(recipe(), 256, 0, 7, arm), "value_gated")
        with self.assertRaises(ValueError):
            transform(candidate(), "value_gated")


if __name__ == "__main__":
    unittest.main()
