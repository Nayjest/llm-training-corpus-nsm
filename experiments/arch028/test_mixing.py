"""CPU checks for the two study arms, including the archived dynamic layout."""

import unittest
from copy import deepcopy

import torch

from training.model import build, sizes
from training.test_value_gated import IDS, MASK, recipe
from training.train import optimizer_of, text_loss
from training.value_gated import from_qwen3

from .mixing import transform


ARMS = ("dynamic", "head")


class MixingTests(unittest.TestCase):
    def test_native_budgets(self):
        # Dynamic final widths from 271f1ee4, experiments/gated/architecture.
        widths = {"4xs": 184, "3xs": 280, "2xs": 376, "xs": 560, "s": 744, "m": 992, "l-c-e10": 1352}
        with torch.device("meta"):
            for size, dynamic_width in widths.items():
                cfg = recipe(size)
                cfg["model"].update(arch="qwen3", backend="native")
                native = build(cfg, cfg["data"]["vocab"], 0, 7)
                main = from_qwen3(native)
                for arm in ARMS:
                    with self.subTest(size=size, arm=arm):
                        net = transform(deepcopy(main), arm)
                        self.assertIs(net.config, net.model.config)
                        self.assertEqual(net.config.model_type, main.config.model_type)
                        self.assertIs(net.lm_head.weight, net.model.embed_tokens.weight)
                        width = dynamic_width if arm == "dynamic" else main.config.final_ffn_width
                        self.assertEqual(net.config.final_ffn_width, width)
                        self.assertEqual(net.model.layers[-1].block.down.in_features, width)
                        gap = sizes(native)["total"] - sizes(net)["total"]
                        self.assertTrue(0 <= gap < 24 * net.config.hidden_size)

    @torch.no_grad()
    def test_shared_initialization(self):
        # XS exercises the packed FFN trim. At 4XS both arms match even the scaled logits.
        for size in ("xs", "4xs-scale4"):
            main = build(recipe(size), 97, 0, 7).eval()
            for arm in ARMS:
                with self.subTest(size=size, arm=arm):
                    net = deepcopy(main)
                    first = net.model.layers[0]
                    rng = torch.get_rng_state()
                    self.assertIs(transform(net, arm), net)
                    self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                    self.assertIs(first, net.model.layers[0])
                    self.assertFalse(any(layer.training for layer in net.model.layers))
                    expected = main.state_dict()
                    for i, layer in enumerate(net.model.layers[1:], 1):
                        key = f"model.layers.{i}.block.mix"
                        if arm == "dynamic":
                            del expected[key]
                            expected[f"model.layers.{i}.value_gate"] = torch.zeros_like(layer.gate)
                        else:
                            expected[key] = torch.full((layer.block.heads,), .5)
                    last = f"model.layers.{len(net.model.layers) - 1}.block."
                    width = net.config.final_ffn_width
                    halves = expected[last + "gate_up.weight"].unflatten(0, (2, -1))
                    expected[last + "gate_up.weight"] = halves[:, :width].flatten(0, 1)
                    expected[last + "down.weight"] = expected[last + "down.weight"][:, :width]
                    torch.testing.assert_close(net.state_dict(), expected, rtol=0, atol=0)
                    if width == main.config.final_ffn_width:
                        torch.testing.assert_close(net(IDS).logits, main(IDS).logits, rtol=0, atol=0)

    def test_compiled_update_and_cache(self):
        cfg = recipe()
        for arm in ARMS:
            with self.subTest(arm=arm):
                net = transform(build(cfg, 97, 0, 7), arm)
                opt = optimizer_of(net, cfg["train"])
                decay = {id(p) for g in opt.param_groups if g["weight_decay"] for p in g["params"]}
                decoder = torch.compile(net.model, backend="eager", fullgraph=True, dynamic=False)
                loss, _ = text_loss(net, decoder, IDS, len(IDS), 0)
                loss.backward()
                for layer in net.model.layers[1:]:
                    p = layer.value_gate if arm == "dynamic" else layer.mix
                    self.assertEqual(id(p) in decay, arm == "dynamic")
                    self.assertTrue(torch.isfinite(p.grad).all())
                    self.assertTrue((p.grad.reshape(layer.block.heads, -1).abs().sum(1) > 0).all())
                opt.step()
                self.check_cache(net.eval(), arm)

    @torch.no_grad()
    def check_cache(self, net, arm):
        inputs = []

        def capture(module, args, output):
            inputs.append((args[0], output.chunk(3, dim=-1)[2]))

        full = net(IDS, attention_mask=MASK, use_cache=False).logits
        for layer in net.model.layers:
            layer.block.qkv.register_forward_hook(capture)
        cache = net(IDS[:, :-1], attention_mask=MASK[:, :-1], use_cache=True).past_key_values
        for i, (z, v) in enumerate(inputs):
            if i:
                layer = net.model.layers[i]
                a = (z @ layer.value_gate.T).sigmoid() if arm == "dynamic" else layer.mix
                a = a.repeat_interleave(net.config.head_dim, dim=-1)
                v = (1 - a) * v + a * inputs[0][1]
            torch.testing.assert_close(cache.layers[i].values.transpose(1, 2).flatten(2), v)
        last = net(IDS[:, -1:], attention_mask=MASK, past_key_values=cache, use_cache=True)
        torch.testing.assert_close(last.logits, full[:, -1:])

    def test_invalid_arms(self):
        net = build(recipe(), 97, 0, 7)
        with self.assertRaises(ValueError):
            transform(net, "unknown")
        with self.assertRaises(ValueError):
            transform(transform(net, "head"), "dynamic")


if __name__ == "__main__":
    unittest.main()
