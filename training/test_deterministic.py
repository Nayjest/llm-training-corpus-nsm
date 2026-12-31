"""Deterministic runs (training/README.md#deterministic-runs): the switch, and a
config that differs from its plain recipe only in it and its name.

    python -m unittest training.test_deterministic
"""

from __future__ import annotations

import os
import tomllib
import unittest

import torch

from training import train
from training.common import REPO

CONFIGS = REPO / "training" / "configs"


class TestDeterministic(unittest.TestCase):
    def test_the_switch_sets_the_workspace_and_the_algorithms(self):
        before = os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        was = torch.are_deterministic_algorithms_enabled()
        try:
            train.deterministic()
            self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
        finally:
            torch.use_deterministic_algorithms(was)
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
            if before is not None:
                os.environ["CUBLAS_WORKSPACE_CONFIG"] = before

    def test_two_cpu_steps_repeat_exactly(self):
        was = torch.are_deterministic_algorithms_enabled()
        try:
            train.deterministic()

            def weights():
                torch.manual_seed(0)
                model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4))
                opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
                x, y = torch.randn(32, 8), torch.randint(0, 4, (32,))
                for _ in range(2):
                    opt.zero_grad()
                    torch.nn.functional.cross_entropy(model(x), y).backward()
                    opt.step()
                return torch.cat([p.detach().flatten() for p in model.parameters()])

            self.assertTrue(torch.equal(weights(), weights()))
        finally:
            torch.use_deterministic_algorithms(was)

    def test_the_det_config_is_its_recipe_with_the_flag(self):
        plain = tomllib.loads((CONFIGS / "qwen3-s-c-fast-x3.toml").read_text(encoding="utf-8"))
        det = tomllib.loads((CONFIGS / "qwen3-s-c-fast-x3-det.toml").read_text(encoding="utf-8"))
        self.assertEqual(det.pop("name"), "qwen3-s-c-fast-x3-det")
        plain.pop("name")
        self.assertIs(det["train"].pop("deterministic"), True)
        self.assertEqual(det, plain)


if __name__ == "__main__":
    unittest.main()
