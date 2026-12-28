"""Protocol checks without a GPU, network or the original results."""

import copy
from pathlib import Path
import tempfile
import unittest

from experiments.fast_study.analyze import (
    PARAMETERS, audit, calibration, cases, chat_trace, dataset, score, transitions,
)
from experiments.fast_study.run import BPE, CONTROLS, ROOT, SIZES, recipe
from training import common
from training.cloud import config


def timing_job(size):
    windows = [dict(step=i, loss=1.5, tokens=18, seconds=2.) for i in range(10, 101, 10)]
    m = dict(windows=windows, parameters=PARAMETERS[size], scores=[], targets_s=9., train_s=20.)
    return dict(size=size, seed=0, mode="timing", complete=True, cfg=recipe(size), data=dataset(), source="test",
                steps=100, schedule_steps=15100, train_records=1000, tokenizer=BPE, arms=CONTROLS[:2],
                prompts=common.sha256(ROOT / "prompts.json"), environment={"gpu": "test"},
                packed=[dict(sha256="0"*64, targets=180, steps=100)],
                models={"q": m, "packed": copy.deepcopy(m)})


class AuditTests(unittest.TestCase):
    def test_grid(self):
        jobs = config.load(ROOT / "launch.yml")["runs"]
        self.assertEqual(len(jobs), 16)
        expected = {f"{s}{seed}" for s in SIZES[-3:] for seed in range(3)}
        expected |= {"screen-" + s for s in SIZES[-3:]} | {"timing-" + s for s in SIZES[:-3]}
        self.assertEqual({Path(j["results"]).name for j in jobs}, expected)
        self.assertTrue(all(j["languages"] == ["en", "es", "pl", "uk"] for j in jobs))

    def test_parallel_grid(self):
        jobs = config.load(ROOT / "parallel.yml")["runs"]
        self.assertEqual(len(jobs), 9)
        expected = {f"parallel-{s}{seed}" for s in SIZES[-3:] for seed in range(3)}
        self.assertEqual({Path(j["results"]).name for j in jobs}, expected)
        for job in jobs:
            name = Path(job["results"]).name
            self.assertIn(f"run {name[-2]} {name[-1]} {job['results']} --mode full --challenger parallel",
                          job["command"])

    def test_followup_design(self):
        for file in ("mix", "pair"):
            jobs = config.load(ROOT / f"{file}.yml")["runs"]
            self.assertEqual(len(jobs), 3)
            for job in jobs:
                name = Path(job["results"]).name
                size = name.split("-")[1][0]
                self.assertIn(size, SIZES[-3:])
                if file == "mix":
                    self.assertIn(f"run {size} 0 {job['results']} --mode screen", job["command"])
                else:
                    self.assertIn(f"run {size} 1 {job['results']} --mode full --challenger hybrid factor_value",
                                  job["command"])

    def test_logged_chat_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = dict(models={"q": dict(chat_steps=21, chat_targets=250)}, steps=100, cfg=recipe("s"))
            for step, tokens in ((120, 240), (121, 250)):
                common.append_jsonl(root / "q.jsonl", dict(step=step, tokens=tokens, epoch=10, phase="chat",
                                                         fill=.87, loss=.5, lr=.0001))
            self.assertEqual(len(chat_trace(root, d, "q")), 2)
            d["models"]["q"]["chat_targets"] += 1
            with self.assertRaises(ValueError):
                chat_trace(root, d, "q")

    def test_timing_and_stream_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            streams = {}

            def read(d):
                common.write_json(root / "metrics.json", d)
                return audit(root, d["size"], 0, "timing", CONTROLS[:2], streams)

            d = timing_job("xs")
            m = d["models"]["packed"]
            m["windows"][0]["seconds"] += 1
            m["train_s"] += 1
            changes = read(d)["changes"]["packed-q"]
            self.assertEqual(changes["speed"], 0.)
            self.assertAlmostEqual(changes["time"], 5.)
            m["windows"][1]["tokens"] += 1
            m["windows"][2]["tokens"] -= 1
            with self.assertRaises(ValueError):
                read(d)
            d = timing_job("3xs")
            d["packed"][0]["sha256"] = "f"*64
            with self.assertRaises(ValueError):
                read(d)
            for key, value in (("complete", False), ("steps", 99), ("tokenizer", "other")):
                d = timing_job("xs")
                d[key] = value
                with self.assertRaises(ValueError):
                    read(d)

    def test_calibration_uses_only_the_paired_prefix(self):
        points = [dict(step=i, loss=1., seconds=1., tokens=100) for i in range(20, 101, 20)]
        native = dict(windows=points, scores=[], targets_s=100., parameters=PARAMETERS["s"])
        other = [dict(w, seconds=.8) for w in points]
        other[0]["seconds"] = 20.
        other.append(dict(step=120, seconds=1000., tokens=100))
        d = dict(size="s", calibration=native, models={"parallel": dict(windows=other)})
        self.assertAlmostEqual(calibration(d, "parallel")["speed"], 25.)
        for k, v in (("step", 80), ("tokens", 101), ("seconds", 0), ("loss", float("nan"))):
            with self.subTest(k=k):
                bad = copy.deepcopy(d)
                bad["calibration"]["windows"][1][k] = v
                with self.assertRaises(ValueError):
                    calibration(bad, "parallel")

    def test_saved_reply_checks(self):
        items = cases()
        answers = [r["expect"][0] for r in items]
        flags = [True] * len(items)
        counts, passed = score(dict(answers=answers, ended=flags))
        self.assertTrue(all(passed))
        self.assertEqual(sum(counts["bench_" + k] for k in ("en", "es", "pl", "uk")), 495)
        self.assertEqual(transitions(passed, [False] * len(items)),
                         dict(gained=881, lost=0, core_gained=495, core_lost=0))
        self.assertEqual((counts["all"], counts["bench"], counts["reasoning"]), (881, 495, 125))
        for bad in (answers[:-1], answers + [""], [None, *answers[1:]]):
            with self.assertRaises(ValueError):
                score(dict(answers=bad, ended=flags))


if __name__ == "__main__":
    unittest.main()
