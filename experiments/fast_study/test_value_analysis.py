"""Selection rule and evidence checks for the three Value follow-ups."""

from copy import deepcopy
import unittest

from experiments.fast_study.analyze import LARGE, PARAMETERS, RESULTS, cases
from experiments.fast_study.run import CONTROLS, ROOT, VALUE_TRIALS
from experiments.fast_study.value_analysis import check_trial, eligible, expected_parameters, negatives, overview
from training import common
from training.cloud import config


class TrialAuditTests(unittest.TestCase):
    def test_grid(self):
        items = []
        for f in ("value-s", "value-ml", "value-confirm"):
            for run in config.load(ROOT / f"{f}.yml")["runs"]:
                arm, part = run["name"].split("-")
                size, seed = part
                self.assertEqual(run["results"], f"experiments/fast_study/results/{run['name']}")
                self.assertIn(f"run {size} {seed} {run['results']} --mode full --challenger {arm}", run["command"])
                self.assertEqual(run["languages"], ["en", "es", "pl", "uk"])
                items.append((arm, size, int(seed)))
        self.assertCountEqual(items, [(k, s, i) for k in VALUE_TRIALS for s in LARGE for i in range(3)])

    def test_negative_checks(self):
        yes = {"en": "Yes.", "es": "Sí.", "pl": "Tak.", "uk": "Так."}
        replies = [yes[q["lang"]] for q in cases()]
        counts = negatives(replies, [False] * len(replies))
        self.assertEqual((counts["logic_yes"], counts["other_yes"]), (4, 41))
        counts = negatives(replies, [True] * len(replies))
        self.assertEqual(counts["other_yes"], 0)

    def test_shared_baselines_and_joint_wins(self):
        base = dict(probe=75, bench=225, all=360)
        trials = [dict(size="s", seed=0, arm=arm, controls=dict.fromkeys(CONTROLS, base),
                       values=dict(probe=76, bench=226, all=total))
                  for arm, total in zip(VALUE_TRIALS, (361, 360, 359), strict=True)]
        summary = overview(trials)
        self.assertIn("| Packed | 1 | 75.00% | 225.0 | 360.0 | – |", summary)
        self.assertIn("| Decay | 1 | 76.00% | 226.0 | 361.0 | 1 |", summary)
        self.assertIn("| Gated | 1 | 76.00% | 226.0 | 360.0 | 0 |", summary)

    def test_decision_is_joint(self):
        rows = [dict(arm=VALUE_TRIALS[0], size=s, seed=i, changes={"packed": {"all": 1, "probe": .2}},
                     prefix={"q": {"speed": 10}}) for s in LARGE for i in range(3)]
        self.assertTrue(eligible(rows))
        self.assertFalse(eligible(rows[1:]))
        self.assertFalse(eligible(rows[1:] + [rows[-1]]))
        for metric in ("all", "probe"):
            sample = deepcopy(rows)
            sample[0]["changes"]["packed"][metric] = -3
            self.assertFalse(eligible(sample))
        rows[0]["prefix"]["q"]["speed"] = -20
        self.assertFalse(eligible(rows))

    def test_catches_mask_and_parameter_changes(self):
        # Exercise the new checks on a synthetic extension of an archived control.
        replay = common.read_json(RESULTS / "replay.json")
        job = common.read_json(RESULTS / "s0/metrics.json")
        model = job["models"][CONTROLS[-1]]
        arm = "value_depth"
        job["models"] = {arm: model}
        model["parameters"] = expected_parameters(job["cfg"]["model"], arm, PARAMETERS["s"])
        model["before_chat"] = model["scores"][-1]
        model["chat_hashes"] = {k: replay["seeds"]["0"]["chat"][k] for k in ("ids_sha256", "mask_sha256")}
        self.assertEqual(len(check_trial(job, arm, replay)["mix"]), 10)
        model["parameters"] += 1
        with self.assertRaises(ValueError):
            check_trial(job, arm, replay)
        model["parameters"] -= 1
        model["chat_hashes"]["mask_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            check_trial(job, arm, replay)


if __name__ == "__main__":
    unittest.main()
