"""Production text pass and in-place instruction loss masks."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from training import train
from training.model import build
from training.test_value_gated import IDS, MASK, recipe


class TextDecoder(unittest.TestCase):
    def test_short_cpu_and_legacy_paths_are_eager(self):
        cfg = recipe()
        model = build(cfg, 97, 0, 1)
        self.assertIs(train.text_decoder(model, 9000), model.model)
        cfg["model"]["arch"] = "qwen3"
        old = build(cfg, 97, 0, 1)
        with (patch.object(train, "device_of", return_value=torch.device("cuda")),
              patch.object(train.sys, "platform", "linux"),
              patch.object(train.torch.cuda, "is_bf16_supported", return_value=True) as bf16,
              patch.object(train.importlib.util, "find_spec", return_value=object()) as triton,
              patch.object(train.torch, "compile") as compile_fn):
            self.assertIs(train.text_decoder(old, 9000), old.model)
            self.assertIs(train.text_decoder(model, 2499), model.model)
            compile_fn.assert_not_called()
            self.assertIs(train.text_decoder(model, 2500), compile_fn.return_value)
            compile_fn.assert_called_once_with(model.model, backend="inductor", fullgraph=True, dynamic=False)
            bf16.assert_called_with(including_emulation=False)
            bf16.return_value = False
            self.assertIs(train.text_decoder(model, 9000), model.model)
            bf16.return_value = True
            triton.return_value = None
            self.assertIs(train.text_decoder(model, 9000), model.model)

    def test_compiled_pass_and_short_final_batch(self):
        cfg = recipe()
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
