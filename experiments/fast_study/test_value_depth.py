"""CPU contracts for first-layer values combined with attention across depth."""

import tomllib
import unittest
from pathlib import Path

import torch

from experiments.fast_study.alternative import transform
from experiments.fast_study.model import build


def decoder(depth, arm="value1"):
    path = Path(__file__).resolve().parents[2] / "training/configs/qwen3-4xs.toml"
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    cfg["model"]["layers"] = depth
    return build(cfg, 128, 0, 3, arm)


class ValueDepthTests(unittest.TestCase):
    @torch.no_grad()
    def test_minimal_ffn_reduction_and_uniform_initialization(self):
        ids = torch.tensor([[0, 4, 7, 9], [0, 2, 11, 5]])
        # All production depths plus an unpaired final layer at depth five.
        for depth in (4, 5, 6, 8, 10):
            with self.subTest(depth=depth):
                budget = sum(p.numel() for p in decoder(depth, "q").parameters())
                reference = decoder(depth).eval()
                model = transform(decoder(depth).eval(), "value_depth")
                layers = model.model.layers
                self.assertIsNone(layers[0].mix)
                self.assertTrue(all(b.mix is b.block.mix and b.mix.item() == .5 for b in layers[1:]))
                self.assertEqual(sum(b.query is not None for b in layers), (depth + 1) // 2)
                count = sum(p.numel() for p in model.parameters())
                self.assertLessEqual(count, budget)
                self.assertGreater(count + 3 * model.config.hidden_size, budget)
                keep = layers[-1].block.down.in_features
                reference.model.layers[-1].down.weight[:, keep:].zero_()
                torch.testing.assert_close(model(ids, use_cache=False).logits, reference(ids, use_cache=False).logits,
                                           atol=3e-6, rtol=2e-5)
                layers[-1].query[0].fill_(1.)
                self.assertFalse(torch.allclose(model(ids).logits, reference(ids).logits))

    def test_gradients_first_value_and_cached_decoding(self):
        model = transform(decoder(5), "value_depth")
        ids = torch.tensor([[0, 8, 5, 21, 1, 4], [0, 0, 0, 9, 3, 5]])
        mask = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1]])
        opt = torch.optim.AdamW(model.parameters(), lr=.001)
        seen = []

        def capture(block, args, output):
            seen.append((args[-1], output[-1]))

        handles = [layer.block.register_forward_hook(capture) for layer in model.model.layers]
        try:
            model(ids, attention_mask=mask, labels=ids, use_cache=False).loss.backward()
        finally:
            for handle in handles:
                handle.remove()
        self.assertIsNone(seen[0][0])
        first_v = seen[0][1]
        self.assertIsNotNone(first_v)
        self.assertTrue(all(a is first_v and b is first_v for a, b in seen[1:]))
        for layer in model.model.layers:
            for param in (layer.mix, layer.query):
                if param is not None:
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all())
                    self.assertGreater(param.grad.norm().item(), 0.)
        opt.step()
        restored = transform(decoder(5), "value_depth")
        restored.load_state_dict(model.state_dict(), strict=True)
        with torch.no_grad():
            full = model.eval()(ids, attention_mask=mask, use_cache=False).logits
            prefix = restored.eval()(ids[:, :-1], attention_mask=mask[:, :-1], use_cache=True)
            step = restored(ids[:, -1:], attention_mask=mask, past_key_values=prefix.past_key_values, use_cache=True)
            torch.testing.assert_close(step.logits[:, -1], full[:, -1], atol=3e-6, rtol=2e-5)

    def test_requires_fresh_unscaled_value_arm(self):
        for arm in ("packed", "value", "q"):
            with self.assertRaises(ValueError):
                transform(decoder(4, arm), "value_depth")
        with self.assertRaises(ValueError):
            transform(transform(decoder(4), "value_depth"), "value_depth")


if __name__ == "__main__":
    unittest.main()
