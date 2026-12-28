"""Production text pass, selective source values and historical weight compatibility."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from training import common, train
from training.model import build, export, load_model, prepare, sizes
from training.test_value_gated import IDS, MASK, recipe, update
from training.value_gated import ValueGatedConfig


class SelectiveValues(unittest.TestCase):
    @torch.no_grad()
    def test_ceiling_at_all_widths(self):
        for size in ("4xs", "3xs", "2xs", "xs", "s", "m", "l-c-e10"):
            with self.subTest(size=size):
                cfg = recipe(size)
                m = cfg["model"]
                d, n, f = m["hidden_size"], m["layers"], m["ffn"]
                m["selective_values"] = True
                model = build(cfg, 97, 0, 3)
                params = sizes(model)["total"]
                limit = d * 98 + n * (4 * d * d + 3 * d * f + 2 * d + 2 * m["head_dim"])
                self.assertTrue(0 <= limit - params < 24 * d)
                self.assertIsNone(model.model.layers[0].value_gate)
                for layer in model.model.layers[1:]:
                    self.assertIsNone(layer.mix)
                    self.assertEqual(layer.value_gate.shape, (m["heads"], d))
                    self.assertGreater(layer.value_gate.abs().sum().item(), 0)
                self.assertEqual(model(IDS, use_cache=False).logits.shape, (2, 5, 97))

    def test_sat_gradient_resume_and_cached_export(self):
        cfg = recipe()
        cfg["model"]["selective_values"] = True
        model = build(cfg, 97, 0, 5)
        opt = train.optimizer_of(model, cfg["train"])
        update(model, opt)
        decay = {id(p) for g in opt.param_groups if g["weight_decay"] for p in g["params"]}
        for layer in model.model.layers[1:]:
            self.assertGreater(layer.value_gate.grad.abs().sum().item(), 0.)
            self.assertIn(id(layer.value_gate), decay)
        other = build(cfg, 97, 0, 11)
        other.load_state_dict(model.state_dict(), strict=True)
        other_opt = train.optimizer_of(other, cfg["train"])
        other_opt.load_state_dict(deepcopy(opt.state_dict()))
        update(model, opt)
        update(other, other_opt)
        torch.testing.assert_close(other.state_dict(), model.state_dict(), rtol=0, atol=0)
        model.eval()
        with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
            export(model, Path(tmp))
            loaded, info = load_model(tmp, local_files_only=True, output_loading_info=True)
            self.assertFalse(info["missing_keys"] or info["unexpected_keys"])
            self.assertTrue(loaded.config.selective_values)
            self.assertIs(prepare(loaded, cfg["model"], from_export=True), loaded)
            with self.assertRaisesRegex(SystemExit, "selective_values"):
                prepare(loaded, dict(cfg["model"], selective_values=False), from_export=True)
            full = model(IDS, attention_mask=MASK, use_cache=False).logits
            cache = loaded(IDS[:, :-1], attention_mask=MASK[:, :-1], use_cache=True).past_key_values
            last = loaded(IDS[:, -1:], attention_mask=MASK, past_key_values=cache, use_cache=True)
            torch.testing.assert_close(last.logits, full[:, -1:])
            args = dict(attention_mask=MASK, do_sample=False, max_new_tokens=5)
            self.assertTrue(torch.equal(loaded.generate(IDS, use_cache=True, **args),
                                        model.generate(IDS, use_cache=False, **args)))

    def test_old_scalar_export_without_new_config_field(self):
        cfg = recipe()
        cfg["model"].pop("selective_values", None)
        model = build(cfg, 97, 0, 3).eval()
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            path = Path(tmp)
            export(model, path)
            meta = common.read_json(path / "config.json")
            meta.pop("selective_values", None)
            common.write_json(path / "config.json", meta)
            original = load_model(path, local_files_only=True)
            self.assertIsInstance(original.config, ValueGatedConfig)
            self.assertFalse(original.config.selective_values)
            self.assertEqual(original.model.layers[1].mix.item(), .5)
            torch.testing.assert_close(original(IDS).logits, model(IDS).logits)


class TextDecoder(unittest.TestCase):
    def test_short_cpu_and_legacy_paths_are_eager(self):
        cfg = recipe()
        model = build(cfg, 97, 0, 1)
        self.assertIs(train.text_decoder(model, 9000), model.model)
        cfg["model"]["arch"] = "qwen3"
        old = build(cfg, 97, 0, 1)
        with (patch.object(train, "device_of", return_value=torch.device("cuda")),
              patch.object(train.sys, "platform", "linux"),
              patch.object(train.torch.cuda, "is_bf16_supported", return_value=True),
              patch.object(train.importlib.util, "find_spec", return_value=object()) as triton,
              patch.object(train.torch, "compile") as compile_fn):
            self.assertIs(train.text_decoder(old, 9000), old.model)
            self.assertIs(train.text_decoder(model, 2499), model.model)
            compile_fn.assert_not_called()
            self.assertIs(train.text_decoder(model, 2500), compile_fn.return_value)
            compile_fn.assert_called_once_with(model.model, backend="inductor", fullgraph=True, dynamic=False)
            triton.return_value = None
            self.assertIs(train.text_decoder(model, 9000), model.model)

    def test_compiled_pass_and_short_final_batch(self):
        cfg = recipe()
        cfg["model"]["selective_values"] = True
        model = build(cfg, 97, 0, 4)
        control = deepcopy(model)
        original_keys = tuple(model.state_dict())
        decoder = torch.compile(model.model, backend="eager", dynamic=False, fullgraph=True)
        batch = IDS.masked_fill(MASK == 0, -1)
        # Instruction only in row 0. Preserve row 1 and the prompt as context.
        keep = torch.tensor([[False, False, False, True, True]])
        labels = batch.masked_fill(batch < 0, -100)
        labels[0, :3] = -100
        loss, count = train.text_loss(model, decoder, batch, 2, 0, keep)
        expected = control(IDS, labels=labels, use_cache=False).loss
        self.assertEqual(count.item(), int((labels[:, 1:] >= 0).sum()))
        torch.testing.assert_close(loss, expected)
        loss.backward()
        expected.backward()
        for p, q in zip(model.parameters(), control.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad)
        self.assertEqual(tuple(model.state_dict()), original_keys)
        # A partial batch must never reach the fixed-shape callable.
        partial, _ = train.text_loss(model, None, batch[:1], 2, 0)
        self.assertTrue(torch.isfinite(partial))


if __name__ == "__main__":
    unittest.main()
