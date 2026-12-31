"""`[train] micro_batch`: a step taken a few rows at a time is the whole batch's step."""

import tomllib
import unittest

import torch

from training import common, train
from training.model import build


def tiny():
    cfg = tomllib.loads((common.HERE / "configs/4xs.toml").read_text(encoding="utf-8"))
    cfg["model"]["context"] = 32
    return build(cfg, 97, 0, 7)


def gradients(model, batch, t, mask=None):
    model.zero_grad(set_to_none=True)
    loss, n = train.text_step(model, model.model, batch, t, 0, mask)
    return float(loss.detach()), int(n), [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]


class MicroBatch(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = tiny().float()
        self.batch = torch.randint(1, 97, (8, 32))
        self.batch[3, 20:] = -1                         # a padded row: fewer targets than the others
        self.batch[6, 5:] = -1
        self.mask = torch.ones(5, 32, dtype=torch.bool)  # an instruction window ending inside the batch
        self.mask[1, :12] = False

    def check(self, micro, mask=None):
        whole = gradients(self.model, self.batch, {"batch": 8}, mask)
        parts = gradients(self.model, self.batch, {"batch": 8, "micro_batch": micro}, mask)
        self.assertAlmostEqual(whole[0], parts[0], places=5)
        self.assertEqual(whole[1], parts[1])
        self.assertEqual(len(whole[2]), len(parts[2]))
        for a, b in zip(whole[2], parts[2]):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)

    def test_the_gradient_is_the_whole_batchs(self):
        for micro in (1, 2, 4):
            with self.subTest(micro=micro):
                self.check(micro)

    def test_an_instruction_mask_splits_with_its_rows(self):
        for micro in (2, 4):
            with self.subTest(micro=micro):
                self.check(micro, self.mask)

    def test_rows_without_targets_are_skipped(self):
        self.batch[4:6, 1:] = -1                        # two rows of a micro-batch with nothing to learn
        self.check(2)

    def test_a_chat_step_too(self):
        targets = self.batch[:, 1:].clone()
        targets[targets < 0] = -100
        targets[:, :10] = -100                          # the prompt: no loss on it
        ids = self.batch.clamp(min=0)
        def chat(t):
            self.model.zero_grad(set_to_none=True)
            loss, keep = train.chat_step(self.model, ids, targets, t)
            return float(loss.detach()), int(keep.sum()), [p.grad.clone() for p in self.model.parameters() if p.grad is not None]
        whole, parts = chat({"batch": 8}), chat({"batch": 8, "micro_batch": 2})
        self.assertAlmostEqual(whole[0], parts[0], places=5)
        self.assertEqual(whole[1], parts[1])
        for a, b in zip(whole[2], parts[2]):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)

    def test_a_micro_batch_must_divide_the_batch(self):
        train.check_micro_batch({"batch": 32})
        train.check_micro_batch({"batch": 32, "micro_batch": 16})
        for bad in (0, 5, 64, 16.0, True):
            with self.subTest(micro=bad), self.assertRaisesRegex(ValueError, "whole divisor"):
                train.check_micro_batch({"batch": 32, "micro_batch": bad})
        self.assertEqual(train.micro_rows({"batch": 32}), 32)
        self.assertEqual(train.micro_rows({"batch": 32, "micro_batch": 8}), 8)


if __name__ == "__main__":
    unittest.main()
