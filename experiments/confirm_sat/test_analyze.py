"""Negative controls for the pairing checks in the 0.26.0 study."""

from copy import deepcopy
import json
import unittest

from . import analyze


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def read(arm):
            return json.loads((analyze.HERE / "results" / f"m0-{arm}" / "metrics.json").read_bytes())

        cls.base, cls.sat = read("base"), read("sat")

    def test_matched_pair(self):
        for run in (self.base, self.sat):
            analyze.verify_config(run)
            analyze.verify_epochs(run)
        analyze.verify_pairs(self.base, self.sat)

    def test_different_recipe_fails(self):
        other = deepcopy(self.sat)
        other["cfg"]["train"]["warmup"] += 1
        with self.assertRaisesRegex(ValueError, "recipe"):
            analyze.verify_config(other)

    def test_different_input_fails(self):
        for field in ("packed", "masks", "ids", "tokens"):
            with self.subTest(field=field):
                other = deepcopy(self.sat)
                row = other["epochs"][7] if field == "packed" else other["chat"]
                row[field] = 0
                with self.assertRaisesRegex(ValueError, field):
                    analyze.verify_pairs(self.base, other)


if __name__ == "__main__":
    unittest.main()
