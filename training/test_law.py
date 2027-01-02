"""The scaling law and the plan made from it (training/law.py, training/plan.py)."""

import json
import math
import tempfile
import tomllib
import unittest
from pathlib import Path

from training import common, law, plan


def synthetic(form: str, a: float, b: float, levels: dict, noise=None) -> list[dict]:
    """Cells of several recipes at three sizes and two budgets, drawn from a known law."""
    _, inverse = law.FORMS[form]
    out = []
    for i, (recipe, lv) in enumerate(levels.items()):
        for n in (6.8e6, 14.2e6, 32.1e6):
            for d in (4.8e8, 9.2e8):
                x, y = law.features(n, d)
                value = inverse(lv + a * x + b * y) + (noise[i] if noise else 0)
                out.append({"recipe": recipe, "N": n, "D": d, "y": value, "n": 2, "release": "0.1.0", "id": recipe})
    return out


class Law(unittest.TestCase):
    def test_the_fit_finds_the_exponents_and_levels_it_was_drawn_from(self):
        cs = synthetic("logit", 0.28, 0.30, {"r1": 0.9, "r2": 1.4, "r3": 0.2})
        fitted = law.fit(cs, "logit")
        self.assertAlmostEqual(fitted["a"], 0.28, places=6)
        self.assertAlmostEqual(fitted["b"], 0.30, places=6)
        self.assertAlmostEqual(fitted["levels"]["r2"], 1.4, places=6)

    def test_a_recipe_predicted_blind_from_one_cell(self):
        cs = synthetic("power", -0.22, -0.24, {"r1": -1.4, "r2": -1.2, "r3": -1.7})
        check = law.blind(cs, "power")
        self.assertLess(check["miss"], 1e-6)
        self.assertEqual(len(check["rows"]), 3 * 5)            # each recipe's five other cells
        self.assertTrue(all(r["from"]["N"] == 6.8e6 and r["from"]["D"] == 4.8e8 for r in check["rows"]))
        self.assertGreater(check["no_change"], 1)

    def test_the_form_that_misses_least_is_used(self):
        cs = synthetic("linear", 0.037, 0.036, {"r1": 0.70, "r2": 0.66, "r3": 0.75})
        fitted, checks = law.best(cs)
        self.assertEqual(fitted["form"], "linear")
        self.assertLess(checks["linear"]["miss"], checks["power"]["miss"])

    def test_a_level_from_a_cell_reproduces_it(self):
        cs = synthetic("logit", 0.28, 0.30, {"r1": 0.9, "r2": 1.4})
        fitted = law.fit(cs, "logit")
        c = cs[3]
        self.assertAlmostEqual(law.predict(fitted, law.level_of(fitted, c), c["N"], c["D"]), c["y"], places=9)

    def test_the_seeds_of_a_cell_are_averaged_and_partial_runs_have_no_cell(self):
        pts = [{"recipe": "r", "N": 1e7, "D": 4.79e8 + i * 1e5, "valid": 0.70 + i / 100, "release": "x", "id": f"r_s{i}"}
               for i in range(3)]
        cs = law.cells(pts, "valid")
        self.assertEqual(len(cs), 1)
        self.assertAlmostEqual(cs[0]["y"], 0.71)
        self.assertEqual(cs[0]["n"], 3)

    def test_the_bench_comes_from_run_json_or_the_eval_file_with_its_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            asked = {"dataset": {"version": "0.1.0"},
                     "result": {"bench_chat": {"passed": 3, "total": 4, "version": "6.0.0"}}}
            self.assertEqual(law._bench(folder, asked), (0.75, "6.0.0"))
            later = {"dataset": {"version": "0.1.0"}, "result": {}}
            self.assertEqual(law._bench(folder, later), (None, None))
            (folder / "eval" / "d0.1.0").mkdir(parents=True)
            rows = [{"bench_version": "7.0.0", "passed": p} for p in (True, False, False, False)]
            (folder / "eval" / "d0.1.0" / "bench_chat.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            self.assertEqual(law._bench(folder, later), (0.25, "7.0.0"))

    def test_bench_versions_are_recipes_of_their_own(self):
        pts = [{"recipe": "r", "N": n, "D": 4.8e8, "bench": 0.4, "bench_version": v, "release": "x", "id": f"r{n}{v}"}
               for n in (6.8e6, 14.2e6) for v in ("6.0.0", "7.0.0")]
        self.assertEqual({c["recipe"] for c in law.cells(pts, "bench")}, {"r/bench 6.0.0", "r/bench 7.0.0"})

    def test_a_micro_batch_is_the_same_recipe(self):
        info = {"config": {"name": "a", "model": {"hidden_size": 256}, "train": {"batch": 32, "epochs": 10}},
                "dataset": {"version": "0.36.0"}}
        other = {"config": {"name": "b", "model": {"hidden_size": 1024},
                            "train": {"batch": 32, "epochs": 20, "micro_batch": 16}},
                 "dataset": {"version": "0.36.0"}}
        self.assertEqual(law.recipe_key(info), law.recipe_key(other))

    def test_one_recipe_alone_determines_nothing(self):
        with self.assertRaisesRegex(ValueError, "no recipe has two"):
            law.fit([{"recipe": "r", "N": 1e7, "D": 3e8, "y": 0.7, "n": 1}], "logit")


class Plan(unittest.TestCase):
    def test_the_ladders_parameters_are_the_trained_models(self):
        """The plan's count of the trained sizes is what their runs report, within the norms."""
        for name, config in (("s", "s-c-e10"), ("m", "m-c-e10"), ("l", "l-c-e10")):
            cfg = tomllib.loads(common.config_path(config).read_text(encoding="utf-8"))
            self.assertEqual(plan.shape(cfg["model"]), plan.LADDER[name])
        reported = {"s": 6_817_031, "m": 14_154_119, "l": 32_116_489}     # parameters.non_embedding of runs
        for name, n in reported.items():
            self.assertAlmostEqual(plan.non_embedding(*plan.LADDER[name]) / n, 1, delta=0.001)

    def test_time_a_token_is_fitted_to_the_timed_sizes(self):
        t0, peak = 0.9e-6, 45e12
        rows = []
        for config in ("s-c-e10", "m-c-e10", "l-c-e10"):
            cfg = tomllib.loads(common.config_path(config).read_text(encoding="utf-8"))
            f = plan.flops(*plan.shape(cfg["model"]))
            rows.append({"config": f"training/configs/{config}.toml", "batch": 32, "tokens_per_second": 1 / (t0 + f / peak)})
        rows.append({"config": "training/configs/s-c-e10.toml", "batch": 64, "tokens_per_second": 1.0})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "timing.json"
            path.write_text(json.dumps({"gpu": "RTX 3090", "rows": rows}), encoding="utf-8")
            fitted = plan.speed(path)
        self.assertAlmostEqual(fitted["t0"] / t0, 1, places=6)
        self.assertAlmostEqual(fitted["peak"] / peak, 1, places=6)

    def test_a_budget_buys_the_tokens_its_time_allows_and_marks_what_is_outside(self):
        cs = synthetic("logit", 0.28, 0.30, {"r1": 0.9, "r2": 1.4})
        fitted = law.fit(cs, "logit")
        laws = {"valid": (fitted, 0.9), "probe": (fitted, 0.5)}
        timing = {"t0": 1e-6, "peak": 40e12}
        rec = {"per_epoch": 4.6e7}
        rows = plan.table(rec, laws, timing, 1.3, {"N": 3.2e7, "tokens_per_parameter": 7}, minutes=60)
        for r in rows:
            n = plan.non_embedding(*plan.LADDER[r["size"]])
            spt = plan.seconds_per_token(timing, plan.flops(*plan.LADDER[r["size"]]), 1.3)
            self.assertAlmostEqual(r["D"] * spt, 3600, places=3)
            self.assertAlmostEqual(r["valid"], 100 * law.predict(fitted, 0.9, n, r["D"]), places=9)
        outside = {r["size"]: r["outside"] for r in rows}
        self.assertEqual(outside["l"], "")
        self.assertIn("larger than any trained", outside["2xl"])

    def test_the_supply_splits_exhaustive_kinds_from_drawn_stories(self):
        from nsm import release
        exhaustive = next(iter(release.ONE_PASS))
        stats = {"languages": {"en": {"types": {exhaustive: 60, "talk": 10, "story_kind": 30},
                                      "curve": [[1000, 990], [2000, 1960]]}}}
        got = plan.supply(stats)["en"]
        self.assertAlmostEqual(got["exhaustive"], 0.6)
        self.assertEqual(got["stories"], 30)
        self.assertAlmostEqual(got["distinct"], 2000 * 2000 / 80)

    def test_a_target_is_reached_exactly(self):
        cs = synthetic("logit", 0.28, 0.30, {"r1": 0.9, "r2": 1.4})
        fitted = law.fit(cs, "logit")
        laws = {"valid": (fitted, 0.9), "probe": (fitted, 0.5)}
        rows = plan.table({"per_epoch": 4.6e7}, laws, {"t0": 1e-6, "peak": 40e12}, 1.0,
                          {"N": 3.2e7, "tokens_per_parameter": 7}, target=80)
        self.assertTrue(all(math.isclose(r["valid"], 80, abs_tol=1e-9) for r in rows))
        self.assertEqual([r["size"] for r in rows], list(plan.LADDER))
        self.assertTrue(all(a["D"] > b["D"] for a, b in zip(rows, rows[1:])))   # a larger model needs fewer tokens


    def test_at_its_optimum_a_size_takes_the_time_the_next_needs_for_the_floor(self):
        timing = {"t0": 1e-6, "peak": 40e12}
        best = plan.optimum(timing, floor=5)
        names = list(plan.LADDER)
        self.assertEqual(list(best), names[:-1])          # the largest has no next size
        for k, up in zip(names, names[1:]):
            spt = lambda s: plan.seconds_per_token(timing, plan.flops(*plan.LADDER[s]), 1.0)
            n_up = plan.non_embedding(*plan.LADDER[up])
            self.assertAlmostEqual(best[k] * spt(k), 5 * n_up * spt(up), delta=1e-6 * best[k] * spt(k))
            tpp = best[k] / plan.non_embedding(*plan.LADDER[k])
            self.assertTrue(8 < tpp < 30, (k, tpp))
        cs = synthetic("logit", 0.28, 0.30, {"r1": 0.9, "r2": 1.4})
        laws = {"valid": (law.fit(cs, "logit"), 0.9)}
        rows = plan.table({"per_epoch": 5e7}, laws, timing, 1.3, {"N": 3.2e7, "tokens_per_parameter": 7},
                          best=best)
        self.assertEqual([r["size"] for r in rows], names[:-1])
        self.assertTrue(all(r["D"] == best[r["size"]] for r in rows))


if __name__ == "__main__":
    unittest.main()
