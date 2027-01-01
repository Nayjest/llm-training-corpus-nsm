"""Inference checks for a weight-tied second pass on vg5."""

import tomllib
import unittest

import torch

from experiments.vg6lab.recur import adapt
from training import common
from training.model import build


def model(size="s", vocab=97):
    cfg = tomllib.loads((common.HERE / "configs" / f"{size}-c-e10.toml").read_text(encoding="utf-8"))
    cfg["model"]["arch_version"] = 5
    net = build(cfg, vocab, 0, 0).eval()
    for layer in net.model.layers:
        layer.taps.normal_(std=.1)
        layer.gate.normal_(std=.02)
    return net


class RepeatTests(unittest.TestCase):
    @torch.no_grad()
    def test_exact_second_pass_and_identical_weights(self):
        for size in ("s", "m", "l"):
            with self.subTest(size=size):
                net = model(size, 8192)
                params = {id(p): p.numel() for p in net.parameters()}
                keys = set(net.state_dict())
                types = net.config.layer_types
                ids = torch.randint(1, 97, (2, 13))
                baseline = net(ids, use_cache=False).logits
                layer = net.model.layers[len(types) // 2 + 1]

                def reference(block, args, result):
                    x, first_v = result
                    twice, _ = block.forward(x, *args[1:])
                    return x + (twice - x) / 4, first_v

                hook = layer.register_forward_hook(reference)
                expected = net(ids, use_cache=False).logits
                hook.remove()
                self.assertIs(net, adapt(net))
                self.assertEqual(types + ["hybrid"], net.config.layer_types)
                self.assertEqual(params, {id(p): p.numel() for p in net.parameters()})
                self.assertEqual(keys, set(net.state_dict()))
                actual = net(ids, use_cache=False).logits
                self.assertFalse(torch.allclose(actual, baseline))
                torch.testing.assert_close(actual, expected)
                with self.assertRaises(ValueError):
                    adapt(net)

    @torch.no_grad()
    def test_left_padding_and_independent_caches(self):
        net = model()
        ids = torch.randint(1, 97, (2, 71))
        mask = torch.ones_like(ids)
        mask[0, :12] = 0
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
        args = dict(attention_mask=mask, max_new_tokens=4, do_sample=False, num_beams=3)
        net.generate(ids, use_cache=True, cache_implementation="static", **args)
        adapt(net)
        ref = net(ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
        single = net(ids[:1, 12:], use_cache=False).logits
        torch.testing.assert_close(single, ref[:1, 12:], atol=1e-5, rtol=1e-4)
        n = len(net.model.layers)
        cache = None
        for i, j in ((0, 63), (63, 70), (70, 71)):
            part = net(ids[:, i:j], attention_mask=mask[:, :j], position_ids=pos[:, i:j],
                       past_key_values=cache, use_cache=True)
            cache = part.past_key_values
            self.assertEqual(len(cache.layers), n + 1)
            first, second = cache.layers[n // 2 + 1], cache.layers[n]
            self.assertEqual(first.keys.shape[-2], j)
            self.assertEqual(second.keys.shape[-2], j)
            self.assertFalse(torch.equal(first.keys, second.keys))
            self.assertFalse(torch.equal(first.conv_states[0], second.conv_states[0]))
            torch.testing.assert_close(part.logits, ref[:, i:j], atol=1e-5, rtol=1e-4)
        expected = net.generate(ids, use_cache=False, **args)
        for impl in ("dynamic", "static"):
            actual = net.generate(ids, use_cache=True, cache_implementation=impl, **args)
            self.assertTrue(torch.equal(actual, expected), impl)


if __name__ == "__main__":
    unittest.main()
