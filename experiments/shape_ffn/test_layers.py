"""CPU checks for the experiment. No production decoder substitutions."""
import unittest

import torch

from training.model import sizes
from .run import recipe
from .layers import ARMS, candidate, describe


class TestLayers(unittest.TestCase):
    def test_budget_and_shapes(self):
        for size in "sml":
            cfg = recipe(size)
            m = cfg["model"]
            for arm in ARMS:
                net, count = candidate(cfg, 8192, 0, 0, arm)
                g = describe(net, arm)
                p = sizes(net)["total"]
                print(size, arm, p, g, flush=True)
                self.assertTrue(0 <= count - p < .0005 * count)
                self.assertEqual(net.model.embed_tokens.weight.data_ptr(), net.lm_head.weight.data_ptr())
                if arm == "base":
                    reference = g["ffn"]
                if arm == "relu2":
                    self.assertEqual(g["ffn"], [w * 3 // 2 for w in reference])
                else:
                    self.assertTrue(all(w % 8 == 0 for w in g["ffn"]))
                if arm in ("wide", "deep"):
                    delta = 1 if arm == "wide" else -1
                    self.assertEqual(g["width"], m["hidden_size"] + 64 * delta)
                    self.assertLess((g["layers"] - m["layers"]) * delta, 0)
                else:
                    self.assertEqual(p, count)
                    self.assertEqual(g["width"], m["hidden_size"])
                del net

    def test_generation_and_training(self):
        cfg = recipe("s")
        for arm in ARMS:
            with self.subTest(arm=arm):
                torch.compiler.reset()
                net, count = candidate(cfg, 8192, 0, 0, arm)
                self.assertLessEqual(sizes(net)["total"], count)
                tokens = torch.randint(1, 128, (2, 32))
                net.train()
                graph = torch.compile(net.model, backend="eager", fullgraph=True, dynamic=False)
                with torch.autocast("cpu", torch.bfloat16):
                    hidden = graph(input_ids=tokens, use_cache=False).last_hidden_state
                    loss = net.lm_head(hidden[:, -3:]).float().square().mean()
                loss.backward()
                for name, p in net.named_parameters():
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
                net.eval()
                with torch.no_grad():
                    first = net(tokens, use_cache=False).logits
                    changed = tokens.clone()
                    changed[:, 17:] = 0
                    other = net(changed, use_cache=False).logits
                    torch.testing.assert_close(other[:, :17], first[:, :17], atol=1.e-4, rtol=1.e-4)
                    mask = torch.ones_like(tokens)
                    mask[0, :3] = 0
                    padded = net(tokens, attention_mask=mask, use_cache=False).logits
                    short = net(tokens[:1, 3:], use_cache=False).logits
                    torch.testing.assert_close(padded[:1, 3:], short, atol=1.e-4, rtol=1.e-4)
                    cache = net(tokens[:, :-1], attention_mask=mask[:, :-1], use_cache=True).past_key_values
                    last = net(tokens[:, -1:], attention_mask=mask, past_key_values=cache, use_cache=True)
                    torch.testing.assert_close(last.logits, padded[:, -1:], atol=1.e-4, rtol=1.e-4)


if __name__ == "__main__":
    unittest.main()
