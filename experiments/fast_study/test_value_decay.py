"""Test the intervention, its gradients and the recorded assistant-only inputs."""

from hashlib import sha256
import unittest
from unittest.mock import patch

import torch

from experiments.fast_study.run import decay_scale, make, observe_chat, recipe
from training import data


class DecayTests(unittest.TestCase):
    def test_schedule(self):
        scales = [decay_scale(i / 100) for i in range(101)]
        self.assertEqual(scales[:51], [1.] * 51)
        self.assertAlmostEqual(scales[70], .75)
        self.assertEqual(scales[90:], [.5] * 11)
        self.assertEqual(sorted(scales, reverse=True), scales)

    def test_equivalent_to_rescaled_value_weights(self):
        cfg = recipe("4xs")
        before = make(cfg, 128, 0, 3, "value1").eval()
        decayed = make(cfg, 128, 0, 3, "value_decay").eval()
        ids = torch.tensor([[2, 1, 3, 5, 6, 8]])
        with torch.no_grad():
            torch.testing.assert_close(before(ids).logits, decayed(ids).logits, rtol=0., atol=0.)
            for a, b in zip(before.model.layers[1:], decayed.model.layers[1:], strict=True):
                a.mix.mul_(.5)
                b.mix_scale = decay_scale(1.)
        outputs = [m(ids, labels=ids, use_cache=False) for m in (before, decayed)]
        torch.testing.assert_close(outputs[0].logits, outputs[1].logits)
        for out in outputs:
            out.loss.backward()
        for a, b in zip(before.model.layers[1:], decayed.model.layers[1:], strict=True):
            self.assertTrue(b.mix.grad.abs().item() > 0)
            torch.testing.assert_close(b.mix.grad, a.mix.grad * .5)
        with torch.no_grad():
            prefix = decayed(ids[:, :-1], use_cache=True)
            saved = decayed(ids[:, -1:], use_cache=True, past_key_values=prefix.past_key_values)
            torch.testing.assert_close(saved.logits[:, -1], outputs[1].logits[:, -1])

    def test_capture_consumed_chat_rows(self):
        ids = torch.tensor([[3, 4], [6, 7], [8, 9]])
        masks = torch.tensor([[0, 1], [1, 0], [1, 1]])
        row = {}
        with patch.object(data, "packed", return_value=(ids, 1., masks)) as pack:
            with observe_chat(row, 2):
                out, fill, actual = data.packed()
                self.assertIs(ids, out)
                self.assertIs(masks, actual)
                self.assertEqual(fill, 1.)
            self.assertIs(data.packed, pack)
            with self.assertRaises(ValueError), observe_chat({}, 4):
                data.packed()
        for name, value in [("ids", ids), ("mask", masks)]:
            self.assertEqual(row["chat_hashes"][name + "_sha256"], sha256(value[:2].numpy()).hexdigest())


if __name__ == "__main__":
    unittest.main()
