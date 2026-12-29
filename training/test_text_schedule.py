"""Early text learning rate in the ten-epoch Value + Gated recipe."""
import tomllib
import unittest

from training import common, train


class TextSchedule(unittest.TestCase):
    def recipe(self, size="s"):
        path = common.HERE / f"configs/qwen3-{size}-c-e10.toml"
        return tomllib.loads(path.read_text(encoding="utf-8"))

    def test_packed_boundaries_and_original_tail(self):
        counts = [310, 285, 290, 271, 311, 300, 290, 304, 278, 310]
        end, total = sum(counts[:5]), sum(counts)
        for size in "sml":
            cfg = self.recipe(size)
            t = cfg["train"]
            train.prepare_text_schedule(t, cfg["model"]["arch"], t["epochs"], None)
            self.assertEqual(t["early_lr_boost"], .2)
            self.assertEqual(cfg["chat"].get("lr", t["lr"] * .1), .0001)
            for step in (0, 199, 300, 310, 311, end-1, *range(end, total)):
                expected = train.lr_at(step, total, t)
                if step <= counts[0]:
                    expected *= 1.2
                elif step < end:
                    expected *= 1. + .2 * (end-step) / (end-counts[0])
                self.assertAlmostEqual(train.text_lr_at(step, total, t, counts), expected, places=16)

    def test_legacy_and_resume(self):
        t = self.recipe()["train"]
        old = {k: v for k, v in t.items() if k != "early_lr_boost"}
        for arch, epochs, previous, extra in [
            ("value_gated", 10, old, {}), ("qwen3", 10, None, {}),
            ("value_gated", 1, None, {}), ("value_gated", 20, None, {}),
            ("value_gated", 10, None, {"steps": 500}),
            ("value_gated", 10, None, {"plateau": {"max_steps": 500}}),
        ]:
            current = {**t, **extra}
            train.prepare_text_schedule(current, arch, epochs, previous)
            self.assertEqual(current, {**old, **extra})
            self.assertEqual(train.text_lr_at(200, 500, current, [500]), .001)
        resumed = t.copy()
        train.prepare_text_schedule(resumed, "value_gated", 10, t)
        self.assertEqual(resumed, t)
        self.assertAlmostEqual(train.text_lr_at(200, 5000, resumed, [500]*10), .0012)
