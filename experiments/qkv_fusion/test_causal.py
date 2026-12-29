"""The dense causal control must preserve the baseline's attention semantics."""
from copy import deepcopy
import unittest
import torch

from training.model import build
from experiments.arch028.run import recipe
from .run import DenseDecoder


class DenseTest(unittest.TestCase):
    def test_equivalent_to_explicit_triangle(self):
        for size in "sml":
            with self.subTest(size=size):
                cfg = recipe(size)
                base = build(cfg, 8192, 0, 0).model.train()
                other = deepcopy(base)
                other.__class__ = DenseDecoder
                ids = torch.randint(0, 8192, (2, 33))
                ids[0, 4] = 0  # EOS is a real token in the packed stream
                mask = torch.ones(2, 1, 33, 33, dtype=torch.bool).tril()
                a = base(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
                b = other(input_ids=ids, use_cache=False).last_hidden_state
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
                g = torch.randn_like(a)
                a.backward(g)
                b.backward(g)
                for x, y in zip(base.parameters(), other.parameters(), strict=True):
                    self.assertIsNotNone(x.grad)
                    torch.testing.assert_close(x.grad, y.grad, atol=1e-3, rtol=1e-4)
                ids[:, 20:] = 0
                future = other(ids, use_cache=False).last_hidden_state
                torch.testing.assert_close(future[:, :20], b[:, :20], rtol=0, atol=0)
