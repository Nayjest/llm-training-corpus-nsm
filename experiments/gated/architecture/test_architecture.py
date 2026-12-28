"""CPU contract tests for the research variants. No training output outside this package."""

import math
import unittest
from copy import deepcopy

import torch
import torch.nn.functional as F

from training import train
from training.model import build, sizes
from training.value_gated import ValueGatedForCausalLM, _rotary, from_qwen3

from experiments.gated.architecture import transform
from experiments.gated.architecture.smoke import VARIANTS, recipe, smoke


IDS = torch.tensor([[0, 7, 9, 3, 5, 6, 8, 2], [0, 0, 0, 8, 7, 3, 6, 9]])
MASK = torch.tensor([[1] * 8, [0, 0, 1, 1, 1, 1, 1, 1]])


class ArchitectureTests(unittest.TestCase):
    def test_seven_native_budgets(self):
        # Count actual tied parameters without allocating the large models.
        with torch.device("meta"):
            for size in ("4xs", "3xs", "2xs", "xs", "s", "m", "l-c-e10"):
                cfg = recipe(size)
                cfg["model"].update(arch="qwen3", backend="native")
                native = build(cfg, cfg["data"]["vocab"], 0, 7)
                cap = sizes(native)["total"]
                main = from_qwen3(native)
                for variant in VARIANTS:
                    with self.subTest(size=size, variant=variant):
                        net = transform(deepcopy(main), variant)
                        d = net.config.hidden_size
                        width = net.config.final_ffn_width
                        self.assertIs(net.model.config, net.config)
                        self.assertIs(net.model.embed_tokens.weight, net.lm_head.weight)
                        self.assertEqual(width % 8, 0)
                        self.assertTrue(0 <= cap - sizes(net)["total"] < 24 * d)
                        for i, layer in enumerate(net.model.layers):
                            f = width if i == len(net.model.layers) - 1 else net.config.intermediate_size
                            self.assertEqual(layer.block.qkv.weight.shape, (3 * d, d))
                            self.assertEqual(layer.block.gate_up.weight.shape, (2 * f, d))
                            self.assertEqual(layer.block.down.weight.shape, (d, f))
                            self.assertIsNone(layer.mix)
                            self.assertEqual(getattr(layer, "value_gate", None) is not None,
                                             i > 0 and variant != "no_value")

    @torch.no_grad()
    def test_matched_initialization(self):
        # Real XS shrinks. A reduced-width fixture with exactly 24 output
        # heads across layers exercises the same alignment boundary as M.
        for size in ("xs", "4xs"):
            cfg = recipe(size)
            if size == "4xs":
                cfg["model"].update(heads=6, kv_heads=6, head_dim=8, hidden_size=48)
            ref = build(cfg, cfg["data"]["vocab"], 0, 11).eval()
            for variant in VARIANTS:
                with self.subTest(size=size, variant=variant):
                    net = build(cfg, cfg["data"]["vocab"], 0, 11).eval()
                    rng = torch.get_rng_state()
                    self.assertIs(transform(net, variant), net)
                    self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                    self.assertIs(type(net), ValueGatedForCausalLM)
                    self.assertFalse(any(layer.training for layer in net.model.layers))
                    self.assertNotEqual(net.config.model_type, ref.config.model_type)
                    last = len(net.model.layers) - 1
                    shared = dict(net.named_parameters())
                    for key, w in ref.named_parameters():
                        if key.endswith(".mix"):
                            self.assertNotIn(key, shared)
                            continue
                        actual = shared[key]
                        if key == f"model.layers.{last}.block.gate_up.weight":
                            for a, b in zip(actual.chunk(2), w.chunk(2), strict=True):
                                k = min(len(a), len(b))
                                self.assertTrue(torch.equal(a[:k], b[:k]))
                        elif key == f"model.layers.{last}.block.down.weight":
                            k = min(actual.size(1), w.size(1))
                            self.assertTrue(torch.equal(actual[:, :k], w[:, :k]))
                        else:
                            self.assertTrue(torch.equal(actual, w), key)
                    if size == "4xs" and variant == "no_value":
                        self.assertEqual(net.config.final_ffn_width, ref.config.final_ffn_width + 8)
                    if variant == "sat":
                        other = transform(deepcopy(ref), variant)
                        torch.testing.assert_close(net.state_dict(), other.state_dict(), rtol=0, atol=0)
                    self.assertTrue(torch.isfinite(net(IDS, use_cache=False).logits).all())

    @torch.no_grad()
    def test_control_logits_and_readout(self):
        # At 4XS the widths coincide. Check the full stock path even with
        # trained, non-unit output gating and a readout hook.
        main = build(recipe("4xs-scale4"), 97, 0, 7).eval()
        for layer in main.model.layers:
            layer.gate.normal_(std=0.1)
        dynamic = transform(deepcopy(main), "dynamic")
        self.assertEqual(dynamic.training_logit_scale, 4.)
        torch.testing.assert_close(dynamic(IDS).logits, main(IDS).logits, rtol=0, atol=0)
        control = transform(deepcopy(main), "no_value")
        for layer in main.model.layers[1:]:
            layer.mix.zero_()
        torch.testing.assert_close(control(IDS).logits, main(IDS).logits, rtol=0, atol=0)

    @torch.no_grad()
    def test_cached_values_obey_formula(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                net = transform(build(recipe("4xs"), 97, 0, 7), variant).eval()
                captured = []

                def capture(module, inputs, output):
                    captured.append((inputs[0], output.chunk(3, dim=-1)[2]))

                for layer in net.model.layers:
                    if variant == "dynamic" and layer is not net.model.layers[0]:
                        layer.value_gate.normal_(std=0.1)
                    layer.block.qkv.register_forward_hook(capture)
                cache = net(IDS, use_cache=True).past_key_values
                for i, (z, v) in enumerate(captured):
                    expected = v
                    if i and variant != "no_value":
                        logits = F.linear(z, net.model.layers[i].value_gate)
                        alpha = F.relu(logits) if variant == "sat" else logits.sigmoid()
                        self.assertGreater(alpha.var(dim=1).max().item(), 0.)
                        self.assertGreater(alpha.var(dim=2).max().item(), 0.)
                        a = alpha.repeat_interleave(net.config.head_dim, dim=-1)
                        expected = v + a * captured[0][1]
                        if variant == "dynamic":
                            expected = expected - a * v
                    actual = cache.layers[i].values.transpose(1, 2).flatten(2)
                    torch.testing.assert_close(actual, expected)

    def test_direct_gradient_to_first_values(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                net = transform(build(recipe("4xs"), 97, 0, 7), variant)
                first, second = net.model.layers[:2]
                phases = _rotary(torch.arange(IDS.size(1))[None], net.config.head_dim, net.config.rope_theta)
                x, v1 = first(net.model.embed_tokens(IDS), phases, None, None, 0, None)
                # Isolate the shortcut from the ordinary residual path.
                v1 = v1.detach().requires_grad_()
                y, _ = second(x.detach(), phases, None, None, 1, v1)
                grad, = torch.autograd.grad(y.sum(), v1, allow_unused=True)
                if variant == "no_value":
                    self.assertIsNone(grad)
                else:
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(grad.abs().sum().item(), 0.)

    def test_gradients_optimizer_and_decoding(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                cfg = recipe("4xs")
                net = transform(build(cfg, 97, 0, 7), variant)
                opt = train.optimizer_of(net, cfg["train"])
                decay = {id(p) for g in opt.param_groups if g["weight_decay"] for p in g["params"]}
                labels = IDS.masked_fill(MASK == 0, -100)
                net(IDS, attention_mask=MASK, labels=labels, use_cache=False).loss.backward()
                for key, p in net.named_parameters():
                    self.assertIsNotNone(p.grad, key)
                    self.assertTrue(torch.isfinite(p.grad).all(), key)
                    if key.endswith((".gate", ".value_gate")):
                        self.assertIn(id(p), decay)
                        self.assertGreater(p.grad.abs().sum().item(), 0., key)
                opt.step()
                restored = transform(build(cfg, 97, 0, 19), variant)
                restored.load_state_dict(net.state_dict(), strict=True)
                resumed = train.optimizer_of(restored, cfg["train"])
                resumed.load_state_dict(deepcopy(opt.state_dict()))
                torch.testing.assert_close(resumed.state_dict(), opt.state_dict(), rtol=0, atol=0)
                net.eval()
                restored.eval()
                with torch.no_grad():
                    full = net(IDS, attention_mask=MASK, use_cache=False).logits
                    replay = restored(IDS, attention_mask=MASK, use_cache=False).logits
                    torch.testing.assert_close(replay, full, rtol=0, atol=0)
                    cache = net(IDS[:, :5], attention_mask=MASK[:, :5], use_cache=True).past_key_values
                    for start, end in ((5, 7), (7, 8)):
                        part = net(IDS[:, start:end], attention_mask=MASK[:, :end],
                                   past_key_values=cache, use_cache=True)
                        self.assertEqual(cache.get_seq_length(), end)
                        torch.testing.assert_close(part.logits, full[:, start:end])
                    args = dict(attention_mask=MASK, do_sample=False, max_new_tokens=3)
                    self.assertTrue(torch.equal(net.generate(IDS, use_cache=True, **args),
                                                net.generate(IDS, use_cache=False, **args)))

    def test_training_chat_phase(self):
        rows = smoke()
        for arm, row in rows.items():
            with self.subTest(arm=arm):
                self.assertEqual(row["steps"], 1)
                self.assertTrue(row["updated"])
                self.assertTrue(math.isfinite(row["initial_loss"]))
                self.assertGreater(row["tokens"], 0)
                self.assertEqual(row["tokens"], rows["main"]["tokens"])
        self.assertEqual(rows["dynamic"]["initial_loss"], rows["main"]["initial_loss"])

    def test_invalid_transforms(self):
        net = build(recipe("4xs"), 97, 0, 7)
        with self.assertRaises(TypeError):
            transform(net.model, "sat")
        with self.assertRaises(ValueError):
            transform(net, "unknown")
        with self.assertRaises(ValueError):
            transform(transform(net, "sat"), "dynamic")


if __name__ == "__main__":
    unittest.main()
