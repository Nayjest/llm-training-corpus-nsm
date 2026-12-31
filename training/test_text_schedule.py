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


class PeriodicSchedule(unittest.TestCase):
    """`[train] periodic`: a run of any length reads its first epochs as the ten-epoch run."""

    def recipe(self):
        return tomllib.loads((common.HERE / "configs/qwen3-s-c-e10.toml").read_text(encoding="utf-8"))

    def test_ten_epochs_on_the_release_plan_as_before(self):
        counts = [310, 285, 290, 271, 311, 300, 290, 304, 278, 310]
        plan = train.periodic_plan(10, 0, counts)
        self.assertEqual(plan, {"cycles": 1.0, "per_ten": sum(counts)})
        chat = self.recipe()["chat"]
        self.assertEqual(train.chat_target(chat, sum(counts), plan["per_ten"]), train.chat_target(chat, sum(counts)))
        t = self.recipe()["train"]
        train.prepare_text_schedule(t, "value_gated", 10, None)
        for step in range(0, sum(counts), 7):
            self.assertEqual(train.text_lr_at(step, sum(counts), t, counts, plan.get("boost")),
                             train.text_lr_at(step, sum(counts), t, counts))

    def test_longer_runs_keep_the_boost_and_a_ten_epoch_tail(self):
        t = {**self.recipe()["train"], "periodic": True}
        train.prepare_text_schedule(t, "value_gated", 40, None)
        self.assertEqual(t["early_lr_boost"], .2)
        ten, forty = [300] * 10, [300] * 40
        plan = train.periodic_plan(40, 0, forty)
        self.assertEqual(plan, {"cycles": 4.0, "per_ten": 3000})
        self.assertEqual(train.chat_target({"share": .05}, sum(forty), plan["per_ten"]), 150)
        # the constant phase of the long run is the ten-epoch run's until that one decays
        for step in range(0, 2400, 13):
            self.assertEqual(train.text_lr_at(step, sum(forty), t, forty), train.text_lr_at(step, sum(ten), t, ten))
        fixed = {**self.recipe()["train"]}
        train.prepare_text_schedule(fixed, "value_gated", 40, None)
        self.assertNotIn("early_lr_boost", fixed)            # without periodic, as before
        for extra in ({"steps": 500}, {"plateau": {"max_steps": 500}}):
            steps = {**t, **extra}
            train.prepare_text_schedule(steps, "value_gated", 40, None)
            self.assertNotIn("early_lr_boost", steps)

    def test_a_pool_epoch_holds_several_of_the_release(self):
        t = {**self.recipe()["train"], "periodic": True}
        train.prepare_text_schedule(t, "value_gated", 10, None)
        pool, release = [1200] * 10, [300] * 40
        plan = train.periodic_plan(10, 4, pool)
        self.assertEqual(plan, {"cycles": 4.0, "per_ten": 3000, "boost": (300, 1500)})
        for step in range(0, 2400, 11):
            self.assertAlmostEqual(train.text_lr_at(step, sum(pool), t, pool, plan["boost"]),
                                   train.text_lr_at(step, sum(release), t, release), places=15)

    def test_a_run_shorter_than_the_taper_holds_the_boost(self):
        t = {**self.recipe()["train"], "periodic": True}
        train.prepare_text_schedule(t, "value_gated", 1, None)
        counts = [62]
        for step in (0, 30, 61):
            self.assertEqual(train.text_lr_at(step, 62, t, counts), train.lr_at(step, 62, t) * 1.2)
