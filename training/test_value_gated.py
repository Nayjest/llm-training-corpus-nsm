"""The default decoder must match the measured candidate and survive a real update and export."""

import json
import tempfile
import tomllib
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import Qwen3ForCausalLM

from training import common
from training.model import build, export, load_model, prepare, sizes
from training.train import chat_phase, optimizer_of
from training.value_gated import ValueGatedForCausalLM


def recipe(size="4xs"):
    path = common.HERE / "configs" / f"qwen3-{size}.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))


IDS = torch.tensor([[0, 7, 9, 3, 5], [0, 0, 0, 8, 7]])
MASK = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]])


def update(net, opt):
    opt.zero_grad(set_to_none=True)
    labels = IDS.masked_fill(MASK == 0, -100)
    net(IDS, attention_mask=MASK, labels=labels, use_cache=False).loss.backward()
    opt.step()


class ValueGatedTests(unittest.TestCase):
    def test_compiled_dense_attention(self):
        net = build(recipe(), 97, 0, 7).model.train()
        ref = deepcopy(net)
        attention = []

        def capture(graph, inputs):
            for node in graph.graph.nodes:
                if node.target is torch.nn.functional.scaled_dot_product_attention:
                    attention.append((node.kwargs.get("attn_mask") is None, node.kwargs["is_causal"]))
            return graph.forward

        compiled = torch.compile(net, backend=capture, fullgraph=True, dynamic=False)
        out = compiled(IDS, use_cache=False).last_hidden_state
        self.assertEqual(attention, [(True, True)] * len(net.layers))
        triangle = torch.ones(2, 1, 5, 5, dtype=torch.bool).tril()
        target = ref(IDS, attention_mask=triangle, use_cache=False).last_hidden_state
        torch.testing.assert_close(out, target)
        grad = torch.randn_like(out)
        out.backward(grad)
        target.backward(grad)
        for actual, expected in zip(net.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(actual.grad, expected.grad, atol=1e-4, rtol=1e-4)

        changed = IDS.clone()
        changed[:, -1] = 15
        earlier = compiled(changed, use_cache=False).last_hidden_state[:, :-1]
        torch.testing.assert_close(earlier, out[:, :-1], rtol=0, atol=0)

        # Preserve padding masks and custom positions on the generic path.
        positions = torch.arange(5).expand_as(IDS) + 1
        masked = dict(attention_mask=MASK, position_ids=positions, use_cache=False)
        actual = compiled(IDS, **masked).last_hidden_state
        expected = ref(IDS, **masked).last_hidden_state
        torch.testing.assert_close(actual, expected)
        self.assertEqual(attention[-len(net.layers):], [(False, False)] * len(net.layers))

    @torch.no_grad()
    def test_budget_and_shapes(self):
        for size in ("4xs", "3xs", "2xs", "xs", "s", "m", "l-c-e10"):
            with self.subTest(size=size):
                cfg = recipe(size)
                m = cfg["model"]
                d, n, f = m["hidden_size"], m["layers"], m["ffn"]
                vocab = cfg["data"]["vocab"]
                net = build(cfg, vocab, 0, 7)
                self.assertIsInstance(net, ValueGatedForCausalLM)
                self.assertEqual(net.config.ffn_activation, "gelu")
                self.assertTrue(all(b.geglu for b in net.model.layers))
                self.assertIs(net.lm_head.weight, net.model.embed_tokens.weight)
                self.assertEqual(net.config.final_ffn_width % 8, 0)
                self.assertIsNone(net.model.layers[0].mix)
                self.assertTrue(all(b.mix.item() == .5 for b in net.model.layers[1:]))
                self.assertTrue(all(torch.count_nonzero(b.gate) == 0 for b in net.model.layers))
                native = d * (vocab + 1) + n * (4 * d * d + 3 * d * f + 2 * d + 2 * m["head_dim"])
                old = build(dict(cfg, model=dict(m, arch_version="2.1")), vocab, 0, 7)
                old_count = sizes(old)["total"]
                self.assertTrue(0 <= native - old_count < 24 * d)
                self.assertTrue(0 <= old_count - sizes(net)["total"] < 24 * net.config.hidden_size)
                self.assertEqual(net.config.num_attention_heads, m["heads"] + 1)
                self.assertEqual(net.config.ffn_widths, [b.block.down.in_features for b in net.model.layers])
                del old
                self.assertEqual(net(IDS, use_cache=False).logits.shape, (*IDS.shape, vocab))
                del net

    def test_measured_vg3_shapes(self):
        for size, width, depth, count in (("s", 320, 6, 8_910_533), ("m", 448, 7, 17_297_286),
                                         ("l", 576, 9, 36_309_896)):
            net = build(recipe(size + "-c-e10"), 8192, 0, 0)
            self.assertEqual((net.config.hidden_size, len(net.model.layers), sizes(net)["total"]),
                             (width, depth, count))
            del net

    def test_late_chat_average_uses_live_updates_and_only_changes_final_weights(self):
        cfg = recipe()
        t = dict(cfg["train"], batch=2, log_every=5)
        for enabled in (False, True):
            model = build(cfg, 97, 0, 1)
            opt = optimizer_of(model, t)
            trace = []
            opt.register_step_post_hook(lambda *_: trace.append(model.lm_head.weight.detach().clone()))
            batches = [(IDS, IDS[:, 1:], 1.)] * 5
            with tempfile.TemporaryDirectory() as tmp, patch("training.train.chat_batches", return_value=batches):
                steps, _ = chat_phase(model, opt, [], None, 0, 5, 0, 5, t, lambda _: 0.001,
                                      Path(tmp) / "metrics.jsonl", 0, 0, 0, ema=enabled)
            self.assertEqual(steps, 5)
            if not enabled:
                reference = trace
                torch.testing.assert_close(model.lm_head.weight, trace[-1], rtol=0, atol=0)
            else:
                torch.testing.assert_close(trace, reference, rtol=0, atol=0)
                expected = trace[1].clone()
                for current in trace[2:]:
                    expected.lerp_(current, 0.01)
                torch.testing.assert_close(model.lm_head.weight, expected, rtol=0, atol=0)
                self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)

    def test_optimizer_resume_and_trainable_gates(self):
        cfg = recipe()
        net = build(cfg, 97, 0, 5)
        opt = optimizer_of(net, cfg["train"])
        update(net, opt)
        decay = {id(p) for g in opt.param_groups if g["weight_decay"] for p in g["params"]}
        for layer in net.model.layers:
            self.assertIn(id(layer.gate), decay)
            self.assertGreater(layer.gate.grad.abs().sum().item(), 0.)
            if layer.mix is not None:
                self.assertNotIn(id(layer.mix), decay)
                self.assertGreater(layer.mix.grad.abs().item(), 0.)
        restored = build(cfg, 97, 0, 0)
        restored.load_state_dict(net.state_dict())
        other = optimizer_of(restored, cfg["train"])
        other.load_state_dict(deepcopy(opt.state_dict()))
        update(net, opt)
        update(restored, other)
        torch.testing.assert_close(net.state_dict(), restored.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(opt.state_dict(), other.state_dict(), rtol=0, atol=0)

    @torch.no_grad()
    def test_missing_activation_is_the_original_swiglu(self):
        cfg = recipe()
        cfg["model"]["arch_version"] = "2.1"
        current = build(cfg, 97, 0, 11).eval()
        cfg["model"]["arch_version"] = 1
        old = build(cfg, 97, 0, 11).eval()
        torch.testing.assert_close(current.state_dict(), old.state_dict(), rtol=0, atol=0)
        expected = old(IDS, use_cache=False).logits
        self.assertFalse(torch.equal(current(IDS, use_cache=False).logits, expected))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            export(old, path)
            meta = common.read_json(path / "config.json")
            meta.pop("ffn_activation", None)
            (path / "config.json").write_text(json.dumps(meta), encoding="utf-8")
            restored = load_model(path, local_files_only=True).eval()
            self.assertEqual(restored.config.ffn_activation, "silu")
            torch.testing.assert_close(restored(IDS, use_cache=False).logits, expected, rtol=0, atol=0)

    def test_cache_and_export(self):
        cfg = recipe()
        net = build(cfg, 97, 0, 11)
        update(net, optimizer_of(net, cfg["train"]))
        net.eval()
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            path = Path(tmp) / "run" / "final"
            export(net, path)
            meta = common.read_json(path / "config.json")
            self.assertEqual(meta["model_type"], "nsm_value_gated")
            self.assertIn("AutoModelForCausalLM", meta["auto_map"])
            # Loading must use the installed class, even with no source in the export.
            source = path / "value_gated.py"
            self.assertTrue(source.is_file())
            source.unlink()
            model, info = load_model(tmp, subfolder="run/final", local_files_only=True, output_loading_info=True)
            self.assertFalse(info["missing_keys"] or info["unexpected_keys"])
            self.assertIs(type(model), ValueGatedForCausalLM)
            self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
            self.assertIs(prepare(model, cfg["model"], from_export=True), model)
            full = net(IDS, attention_mask=MASK, use_cache=False).logits
            torch.testing.assert_close(model(IDS, attention_mask=MASK, use_cache=False).logits, full)
            cache = model(IDS[:, :-1], attention_mask=MASK[:, :-1], use_cache=True).past_key_values
            last = model(IDS[:, -1:], attention_mask=MASK, past_key_values=cache, use_cache=True)
            torch.testing.assert_close(last.logits, full[:, -1:])
            args = dict(attention_mask=MASK, do_sample=False, max_new_tokens=5)
            self.assertTrue(torch.equal(model.generate(IDS, use_cache=True, **args),
                                        model.generate(IDS, use_cache=False, **args)))
            with self.assertRaisesRegex(ValueError, "model.arch"):
                prepare(model, {"arch": "qwen3"}, from_export=True)

    def test_old_checkpoints_use_native_qwen3(self):
        cfg = recipe()
        cfg["model"]["arch"] = "qwen3"
        for layout in ("native", "packed"):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as tmp, torch.no_grad():
                cfg["model"]["backend"] = layout
                old = build(cfg, 97, 0, 3).eval()
                export(old, Path(tmp))
                native = load_model(tmp, local_files_only=True)
                self.assertIs(type(native), Qwen3ForCausalLM)
                with self.assertRaisesRegex(ValueError, "model.arch"):
                    prepare(native, recipe()["model"], from_export=True)
                resumed = prepare(native, cfg["model"], from_export=True)
                torch.testing.assert_close(resumed(IDS).logits, old(IDS).logits)
                self.assertIs(type(resumed), type(old))


if __name__ == "__main__":
    unittest.main()
