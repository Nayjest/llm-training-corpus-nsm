"""CPU checks for the two-recurrent-layer placement study."""

import tomllib
import unittest
from copy import deepcopy

import torch

from experiments.vg6lab import placement
from training import common, model


def recipe(size="s"):
    path = common.HERE / "configs" / f"{size}-c-e10.toml"
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    cfg["model"]["arch_version"] = 5
    return cfg


class PlacementTests(unittest.TestCase):
    def test_budget_geometry_and_backward(self):
        for size, slots in (("s", [2, 4]), ("m", [2, 4]), ("l", [3, 6])):
            with self.subTest(size=size):
                cfg = recipe(size)
                prior = deepcopy(cfg)
                control = model.build(cfg, 8192, 0, 7)
                net = placement.build(cfg, 8192, 0, 7)
                self.assertEqual(cfg, prior)
                self.assertEqual(model.sizes(net), model.sizes(control))
                self.assertEqual(control.config.layer_types.count("linear_attention"), 1)
                self.assertIs(net.config, net.model.config)
                self.assertTrue(net.config.canon)
                self.assertEqual(net.config.delta_rank, 48)
                self.assertEqual([i for i, l in enumerate(net.model.layers) if l.edit is not None], slots)
                for i, layer in enumerate(net.model.layers):
                    kind = "linear_attention" if i in slots else "hybrid"
                    self.assertEqual(net.config.layer_types[i], kind)
                    self.assertEqual(layer.taps.shape, (4, net.config.hidden_size))
                    self.assertEqual(layer.block.down.in_features, net.config.ffn_widths[i])
                    torch.testing.assert_close(layer.block.qkv.weight, control.model.layers[i].block.qkv.weight)
                del control
                ids = torch.randint(1, 8192, (1, 68))
                loss = net(ids, labels=ids, use_cache=False).loss
                self.assertTrue(loss.isfinite())
                loss.backward()
                for name, param in net.named_parameters():
                    self.assertIsNotNone(param.grad, name)
                    self.assertTrue(param.grad.isfinite().all(), name)
                for i in slots:
                    self.assertTrue(net.model.layers[i].edit[0].weight.grad.abs().sum() > 0)
                del net, loss

    def test_seed_and_compiled_training(self):
        net = placement.build(recipe(), 8192, 0, 5)
        replica = placement.build(recipe(), 8192, 0, 5)
        torch.testing.assert_close(net.state_dict(), replica.state_dict(), atol=0, rtol=0)
        compiled = torch.compile(net.model, backend="eager", fullgraph=True, dynamic=False)
        ids = torch.randint(1, 8192, (1, 512))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = compiled(ids, use_cache=False).last_hidden_state
            expected = replica.model(ids, use_cache=False).last_hidden_state
        torch.testing.assert_close(out, expected)
        out.sum().backward()
        for i in (2, 4):
            self.assertTrue(net.model.layers[i].edit[0].weight.grad.isfinite().all())

    @torch.no_grad()
    def test_left_pad_cache_and_beam_generation(self):
        net = placement.build(recipe(), 97, 0, 0).eval()
        slots = placement.positions(len(net.model.layers))
        for layer in net.model.layers:
            layer.taps.normal_(std=.1)
        ids = torch.randint(1, 97, (2, 71))
        mask = torch.ones_like(ids)
        mask[0, :12] = 0
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
        full = net(ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
        single = net(ids[:1, 12:], use_cache=False).logits
        torch.testing.assert_close(single, full[:1, 12:], atol=1e-5, rtol=1e-4)
        cache = None
        for i, j in ((0, 63), (63, 70), (70, 71)):
            part = net(ids[:, i:j], attention_mask=mask[:, :j], position_ids=pos[:, i:j],
                       past_key_values=cache, use_cache=True)
            cache = part.past_key_values
            self.assertEqual(cache.get_seq_length(), j)
            states = [cache.layers[k].recurrent_states[0] for k in slots]
            self.assertNotEqual(states[0].data_ptr(), states[1].data_ptr())
            for state in states:
                self.assertEqual(state.shape, (2, net.config.num_attention_heads, 64, 64))
            torch.testing.assert_close(part.logits, full[:, i:j], atol=1e-5, rtol=1e-4)
        args = dict(attention_mask=mask, max_new_tokens=4, do_sample=False, num_beams=3)
        expected = net.generate(ids, use_cache=False, **args)
        for impl in ("dynamic", "static"):
            actual = net.generate(ids, use_cache=True, cache_implementation=impl, **args)
            self.assertTrue(torch.equal(actual, expected), impl)


if __name__ == "__main__":
    unittest.main()
