"""CPU checks for the experiment. No production decoder substitutions."""
import unittest

import torch

from training.model import sizes
from .inputs import recipe
from .layers import ARMS, candidate, describe, cache_bytes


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
                self.assertTrue(0 <= count - p < 24 * m["hidden_size"])
                self.assertEqual(net.model.embed_tokens.weight.data_ptr(), net.lm_head.weight.data_ptr())
                self.assertEqual(g["width"], m["hidden_size"])
                self.assertEqual(g["heads"], m["heads"])
                self.assertEqual(g["layers"], m["layers"])
                self.assertTrue(all(w % 8 == 0 for w in g["ffn"]))
                with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
                    net.eval()
                    seq = torch.arange(64).unsqueeze(0)
                    cache = net(seq, use_cache=True, logits_to_keep=1).past_key_values
                    size_bytes = cache_bytes(cache)
                    expected = 64 * 2 * 2 * m["layers"] * m["hidden_size"]
                    self.assertEqual(size_bytes, expected // (2 if arm in ("gqa", "shared") else 1))
                    print("cache_bytes", size_bytes, flush=True)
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
                    # Compare actual multi-step greedy generation with and without a cache.
                    def generate(cached):
                        return net.generate(input_ids=tokens, attention_mask=mask, do_sample=False,
                                            max_new_tokens=5, use_cache=cached, pad_token_id=0)
                    torch.testing.assert_close(generate(True), generate(False), atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
