"""training.scaling: the decay gain of finished runs, the fitted budget curve and its knee."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from training import scaling


def write_run(root: Path, run_id: str, steps: int, decay: float, curve: list[tuple[int, float, float]]) -> None:
    folder = root / run_id
    folder.mkdir(parents=True)
    info = {"id": run_id, "status": "done", "smoke": False, "steps": steps, "train_seconds": 600,
            "config": {"train": {"epochs": len(curve), "decay": decay}},
            "parameters": {"total": 8_900_000}, "dataset": {"version": "0.1.0"}}
    (folder / "run.json").write_text(json.dumps(info), encoding="utf-8")
    rows = [{"kind": "eval", "step": 0, "epoch": 0, "valid/mean": {"accuracy": 0.0}}]
    rows += [{"kind": "eval", "step": s, "epoch": e, "valid/mean": {"accuracy": a}} for e, s, a in curve]
    rows.insert(1, {"kind": "train", "step": 1, "loss": 3.0})
    (folder / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class Gains(unittest.TestCase):
    def test_final_against_the_constant_phase(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            # ten epochs of 100 steps; the decay starts at step 800, evaluated at epoch 8
            for seed, (held, final) in enumerate([(0.70, 0.78), (0.72, 0.78)]):
                curve = [(e, 100 * e, 0.5) for e in range(1, 8)] + [(8, 801, held), (9, 900, 0.75), (10, 1000, final)]
                write_run(root, f"2026-01-01_x_d0.1.0_s{seed}", 1000, 0.2, curve)
            (row,) = scaling.gains(root)
            self.assertEqual(row["recipe"], "2026-01-01_x_d0.1.0")
            self.assertEqual(row["seeds"], 2)
            self.assertAlmostEqual(row["final"], 78.0)
            self.assertAlmostEqual(row["held"], 71.0)
            self.assertAlmostEqual(row["gain"], 7.0)
            self.assertEqual(row["held_epoch"], 8)

    def test_an_evaluation_after_the_slack_is_in_the_decay(self):
        rows = [{"step": 400, "epoch": 4}, {"step": 820, "epoch": 8}]
        self.assertEqual(scaling.held(rows, 800)["epoch"], 4)


class Fixed(unittest.TestCase):
    def test_only_records_whose_text_both_releases_share(self):
        texts = {("0.1.0", "en"): ["a", "b", "c"], ("0.2.0", "en"): ["c", "a", "new"]}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for run, version, right in [("r1", "0.1.0", {0: True, 1: True, 2: False}),
                                        ("r2", "0.2.0", {0: True, 1: False, 2: False})]:
                folder = root / run / "eval" / f"d{version}"
                folder.mkdir(parents=True)
                (root / run / "run.json").write_text(json.dumps({"dataset": {"version": version}}), encoding="utf-8")
                rows = [{"lang": "en", "split": "valid", "record": i, "type": "t", "told": False,
                         "gold": "x", "predicted": "x" if ok else "y"} for i, ok in right.items()]
                rows.append({"lang": "en", "split": "valid", "record": 0, "type": "t", "told": True,
                             "gold": "x", "predicted": "y"})
                with gzip.open(folder / "answers.jsonl.gz", "wt", encoding="utf-8") as f:
                    f.writelines(json.dumps(r) + "\n" for r in rows)
            found = scaling.fixed(["r1"], ["r2"], root, records=lambda lang, split, v: texts[(v, lang)])
        # shared: "a" (record 0 before, 1 after) and "c" (2 before, 0 after)
        self.assertEqual(found["before"]["all"]["answers"], 2)
        self.assertAlmostEqual(found["before"]["all"]["right"], 50.0)      # a right, c wrong
        self.assertAlmostEqual(found["after"]["all"]["right"], 50.0)       # c right, a wrong
        self.assertEqual(found["versions"], ("0.1.0", "0.2.0"))


class Fit(unittest.TestCase):
    def test_recovers_a_curve_and_its_knee(self):
        top, b, beta = 88.0, 50.0, 0.8
        points = [(e, top - b * e ** -beta) for e in (10, 20, 30, 40)]
        curve = scaling.fit(points)
        self.assertAlmostEqual(curve["top"], top, places=4)
        self.assertAlmostEqual(curve["beta"], beta, places=6)
        # the doubling from 40 adds 50 * (40^-0.8 - 80^-0.8) = 1.12, from 80 0.64
        self.assertEqual(scaling.knee(curve, 1.0, 10), 80)
        self.assertIsNone(scaling.knee(curve, 0.0, 10, stop=1000))

    def test_needs_three_rising_points(self):
        with self.assertRaises(ValueError):
            scaling.fit([(10, 80.0), (20, 82.0)])
        with self.assertRaises(ValueError):
            scaling.fit([(10, 82.0), (20, 81.0), (40, 80.0)])


if __name__ == "__main__":
    unittest.main()
