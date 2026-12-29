"""CPU checks for the experiment. No production decoder substitutions."""
import unittest

import torch

from training.model import build, sizes
from .run import recipe
from .layers import ARMS, kernel, variant


class TestLayers(unittest.TestCase):
    def test_linear_chunks(self):
        torch.manual_seed(0)
        qkv = [torch.randn(2, 4, 512, 16, requires_grad=True) for _ in range(3)]
        ref, fast = [kernel(*qkv, None, blocked) for blocked in (False, True)]
        torch.testing.assert_close(fast, ref, rtol=2.e-5, atol=1.e-6)
        probe = torch.randn_like(ref)
        grads = [torch.autograd.grad(y, qkv, probe) for y in (ref, fast)]
        for a, b in zip(*grads):
            torch.testing.assert_close(a, b, rtol=3.e-5, atol=3.e-6)

    def test_generation_and_training(self):
        cfg = recipe("s")
        cfg["model"].update(hidden_size=64, heads=2, kv_heads=2, head_dim=32, ffn=192, layers=4)
        for arm in ARMS:
            with self.subTest(arm=arm):
                torch.compiler.reset()
                net = build(cfg, 128, 0, 0)
                count = sizes(net)["total"]
                variant(net, arm)
                self.assertLessEqual(sizes(net)["total"], count)
                tokens = torch.randint(1, 128, (2, 128))
                net.train()
                graph = torch.compile(net.model, backend="eager", fullgraph=True, dynamic=False)
                with torch.autocast("cpu", torch.bfloat16):
                    hidden = graph(input_ids=tokens, use_cache=False).last_hidden_state
                    loss = net.lm_head(hidden).float().square().mean()
                loss.backward()
                for name, p in net.named_parameters():
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
                net.eval()
                with torch.no_grad():
                    first = net(tokens, use_cache=False).logits
                    changed = tokens.clone()
                    changed[:, 67:] = 0
                    other = net(changed, use_cache=False).logits
                    torch.testing.assert_close(other[:, :67], first[:, :67], atol=2.e-5, rtol=1.e-4)
                    mask = torch.ones_like(tokens)
                    mask[0, :3] = 0
                    padded = net(tokens, attention_mask=mask, use_cache=False).logits
                    short = net(tokens[:1, 3:], use_cache=False).logits
                    torch.testing.assert_close(padded[:1, 3:], short, atol=2.e-5, rtol=1.e-4)
                    cache = net(tokens[:, :-1], attention_mask=mask[:, :-1], use_cache=True).past_key_values
                    last = net(tokens[:, -1:], attention_mask=mask, past_key_values=cache, use_cache=True)
                    torch.testing.assert_close(last.logits, padded[:, -1:], atol=2.e-5, rtol=1.e-4)


if __name__ == "__main__":
    unittest.main()
