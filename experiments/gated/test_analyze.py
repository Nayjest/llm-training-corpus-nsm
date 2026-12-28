"""Audit the denominators and comparisons independently of the training environment."""

import unittest
from copy import deepcopy
from unittest.mock import patch

from experiments.gated import analyze


def sample(key):
    # The first window costs 100x as much and must be excluded from steady state.
    windows = [dict(step=i * 30, seconds=100 if i == 1 else 1, tokens=50, loss=1.)
               for i in range(1, 21)]
    m = dict(parameters=10, rates=[.001], windows=windows, tokens_s=50.)
    m["600"] = dict(accuracy=.3, bpc_answers=.5)
    return dict(models={"gated": m, "compiled": deepcopy(m)}, complete=True, cpu=False, steps=600,
                arms=["gated", "compiled"], seed=int(key[1]), size=key[0], targets=1000, valid={"en": 2},
                data={"version": "0.26.0"}, tokenizer="tok", packed=key[1], cfg={}, ema={})


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.items = {k: sample(k) for k in analyze.KEYS}

    def screens(self):
        with patch.object(analyze, "read", side_effect=lambda path: self.items[path.parent.name]):
            return analyze.screens(analyze.ROOT, "0.26.0", ["gated", "compiled"])

    def test_incomplete_or_unpaired(self):
        for key, bad in (("packed", "wrong order"), ("tokenizer", "other"), ("complete", False),
                         ("targets", 999), ("cpu", True), ("size", "s")):
            with self.subTest(key=key):
                self.items["l1"] = dict(sample("l1"), **{key: bad})
                with self.assertRaises(ValueError):
                    self.screens()

    def test_compile_cost_included_once(self):
        original = self.screens()
        trial = deepcopy(original)
        for r in trial.values():
            m = r["models"]["compiled"]
            for w in m["windows"][1:]:
                w["seconds"] /= 2
            m["windows"][0]["seconds"] += 5
            m["tokens_s"] = 100
            analyze.throughput(m, r["targets"])
        # Extra five seconds are recovered after 10 more 30-step windows.
        result = analyze.compilation(original, trial)
        self.assertIn("| ALL | +100.0% | -3.8% | 330 |", result)
        trial["m1"]["packed"] = "different"
        with self.assertRaises(ValueError):
            analyze.compilation(original, trial)


if __name__ == "__main__":
    unittest.main()
