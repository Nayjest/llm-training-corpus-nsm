"""The study's SAT transform stays outside the production recipe."""

import unittest

import torch

from training.model import build, sizes
from training.test_value_gated import IDS, MASK, recipe
from training.train import optimizer_of

from .selective import selective


class SelectiveValues(unittest.TestCase):
    @torch.no_grad()
    def test_capacity(self):
        for size in ("4xs", "3xs", "2xs", "xs", "s", "m", "l-c-e10"):
            with self.subTest(size=size):
                cfg = recipe(size)
                m = cfg["model"]
                d, n, f = m["hidden_size"], m["layers"], m["ffn"]
                model = selective(build(cfg, 97, 0, 3))
                cap = d * 98 + n * (4 * d * d + 3 * d * f + 2 * d + 2 * m["head_dim"])
                self.assertTrue(0 <= cap - sizes(model)["total"] < 24 * d)
                for layer in model.model.layers[1:]:
                    self.assertIsNone(layer.mix)
                    self.assertEqual(layer.value_gate.shape, (m["heads"], d))

    def test_gradient_and_cache(self):
        cfg = recipe()
        model = selective(build(cfg, 97, 0, 5))
        opt = optimizer_of(model, cfg["train"])
        model(IDS, labels=IDS, use_cache=False).loss.backward()
        for layer in model.model.layers[1:]:
            self.assertGreater(layer.value_gate.grad.abs().sum().item(), 0.)
        opt.step()
        model.eval()
        with torch.no_grad():
            full = model(IDS, attention_mask=MASK, use_cache=False).logits
            cache = model(IDS[:, :-1], attention_mask=MASK[:, :-1], use_cache=True).past_key_values
            last = model(IDS[:, -1:], attention_mask=MASK, past_key_values=cache, use_cache=True)
            torch.testing.assert_close(last.logits, full[:, -1:])


if __name__ == "__main__":
    unittest.main()
