"""CPU contract checks for the experimental probes. No dataset or model downloads."""

import io
import unittest
from copy import deepcopy
from unittest.mock import patch

import torch

from experiments.gated.optimization import EMA, optimizer_of, probes
from experiments.gated.optimization.curves import RESULTS, Point, curves, first_hit, read, value_curve
from experiments.gated.optimization.smoke import recipe, tiny, update
from training import train


class OptimizerTests(unittest.TestCase):
    def setUp(self):
        self.t = recipe()["train"]

    def test_adamw_matches_training(self):
        a, b = tiny(), tiny()
        opt, ref = optimizer_of(a, self.t), train.optimizer_of(b, self.t)
        self.assertIsInstance(opt, torch.optim.AdamW)
        update(a, opt, self.t, 350, 1000)
        update(b, ref, self.t, 350, 1000)
        torch.testing.assert_close(a.state_dict(), b.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(opt.state_dict(), ref.state_dict(), atol=0, rtol=0)
        with self.assertRaises(ValueError):
            optimizer_of(a, self.t, "typo")

    def test_coverage_and_real_gradients(self):
        net = tiny()
        opt = optimizer_of(net, self.t, "muon")
        self.assertIsInstance(opt, torch.optim.Optimizer)
        self.assertIs(net.model.embed_tokens.weight, net.lm_head.weight)
        ids = [id(p) for g in opt.param_groups for p in g["params"]]
        self.assertCountEqual(ids, [id(p) for p in net.parameters()])
        decayed, rest, matrices = opt.param_groups
        self.assertEqual(decayed["param_names"], [
            "model.embed_tokens.weight", "model.layers.0.gate", "model.layers.1.gate"])
        self.assertEqual(set(matrices["param_names"]), {
            f"model.layers.{i}.block.{proj}.weight" for i in range(2)
            for proj in ("qkv", "out", "gate_up", "down")})
        self.assertEqual(matrices["adjust_lr_fn"], "match_rms_adamw")
        self.assertTrue(all(p.ndim <= 1 for p in rest["params"]))
        self.assertEqual([g["weight_decay"] for g in opt.param_groups], [.1, 0., .1])
        update(net, opt, self.t, 200, 1000)
        self.assertTrue(all(p.grad is None for p in net.parameters()))
        self.assertTrue(all(torch.count_nonzero(layer.gate) for layer in net.model.layers))
        for g in opt.param_groups:
            for p in g["params"]:
                key = "momentum_buffer" if g is matrices else "exp_avg"
                self.assertIn(key, opt.state[p])

    def test_hybrid_matches_independent_native_updates(self):
        net = tiny()
        opt = optimizer_of(net, self.t, "muon")
        # Independent native steps catch double LR scaling and stale group references.
        refs = [[p.detach().clone() for p in g["params"]] for g in opt.param_groups]
        adam = torch.optim.AdamW([dict(params=refs[0], weight_decay=.1),
                                  dict(params=refs[1], weight_decay=0.)],
                                 betas=tuple(self.t["betas"]), fused=False)
        muon = torch.optim.Muon(refs[2], weight_decay=.1, adjust_lr_fn="match_rms_adamw")
        for step in (0, 200, 950):
            lr = train.lr_at(step, 1000, self.t)
            for g in opt.param_groups + adam.param_groups + muon.param_groups:
                g["lr"] = lr
            for g, ref in zip(opt.param_groups, refs):
                for p, q in zip(g["params"], ref):
                    p.grad = torch.randn_like(p)
                    q.grad = p.grad.clone()
            opt.step()
            adam.step()
            muon.step()
            for g, ref in zip(opt.param_groups, refs):
                torch.testing.assert_close(g["params"], ref, rtol=0, atol=0)

    def test_checkpoint_roundtrip_and_schedule_after_load(self):
        model = tiny()
        opt, ema = optimizer_of(model, self.t, "muon"), EMA(model, .9)
        update(model, opt, self.t, 200, 1000, ema)
        saved = io.BytesIO()
        torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), ema=ema.state_dict()), saved)
        saved.seek(0)
        ckpt = torch.load(saved, map_location="cpu", weights_only=True)
        other = tiny()
        other.load_state_dict(ckpt["model"])
        restored, avg = optimizer_of(other, self.t, "muon"), EMA(other)
        restored.load_state_dict(ckpt["optimizer"])
        avg.load_state_dict(ckpt["ema"])
        update(model, opt, self.t, 950, 1000, ema)
        update(other, restored, self.t, 950, 1000, avg)
        self.assertEqual(opt.state_dict()["param_groups"], restored.state_dict()["param_groups"])
        torch.testing.assert_close(opt.state_dict()["state"], restored.state_dict()["state"], atol=0, rtol=0)
        for a, b in ((model, other), (ema, avg)):
            torch.testing.assert_close(a.state_dict(), b.state_dict(), atol=0, rtol=0)
        self.assertEqual([g["lr"] for g in restored.param_groups], [.00025] * 3)
        with self.assertRaises(ValueError):
            restored.load_state_dict(optimizer_of(other, self.t).state_dict())

    def test_ema_average_and_exception_restore(self):
        net = tiny()
        avg = EMA(net, .75)
        avg.update(net)
        gate = net.model.layers[0].gate
        with torch.no_grad():
            gate.fill_(4.)
        avg.update(net)
        with self.assertRaisesRegex(RuntimeError, "evaluation"):
            with avg.average_parameters(net):
                self.assertTrue(torch.all(gate == 1))
                self.assertIs(net.model.embed_tokens.weight, net.lm_head.weight)
                raise RuntimeError("evaluation")
        self.assertTrue(torch.all(gate == 4))
        self.assertEqual(avg.updates, 2)

    def test_schedules(self):
        for size in ("xs", "s", "m", "l"):
            base = recipe(size)["train"]
            original = deepcopy(base)
            cases = probes(base)
            for name, case in cases.items():
                changed = {k for k in base if case.train[k] != base[k]}
                expected = {"higher_lr": {"lr"}, "earlier_decay": {"decay"},
                            "short7": {"epochs", "decay"}, "short8": {"epochs", "decay"}}
                self.assertEqual(changed, expected.get(name, set()))
                total = case.total_steps([100] * 10)
                tail = 300 if name == "earlier_decay" else 200
                self.assertEqual(total, {"short7": 700, "short8": 800}.get(name, 1000))
                t = case.train
                self.assertEqual(train.lr_at(0, total, t), t["lr"] / 200)
                self.assertEqual(train.lr_at(total - tail, total, t), t["lr"])
                self.assertAlmostEqual(train.lr_at(total - tail // 2, total, t), t["lr"] / 2)
                self.assertEqual(train.lr_at(total, total, t), 0.)
            self.assertEqual(cases["short7"].total_steps(list(range(100, 110))), 721)
            self.assertEqual(cases["higher_lr"].train["lr"], base["lr"] * 1.2)
            self.assertEqual(cases["muon"].variant, "muon")
            self.assertEqual(cases["ema"].ema_decay, .99)
            cases["short7"].train["betas"][0] = 0.
            self.assertEqual(base, original)
            self.assertEqual(cases["control"].train, original)
        with self.assertRaises(ValueError):
            cases["short7"].total_steps([10] * 10)


class CurveTests(unittest.TestCase):
    def test_unobserved_threshold_and_missing_time(self):
        points = [Point("1", 59., 1.), Point("2", 60., None), Point("3", 62., 4.)]
        self.assertIs(first_hit(points, 60), points[1])
        self.assertIsNone(first_hit(points, 63))
        row = read(RESULTS / "value_summary.json")[0]
        with patch("pathlib.Path.exists", return_value=False):
            pts = value_curve(row, RESULTS)
        self.assertIsNone(pts[8].seconds)
        self.assertEqual(pts[9].seconds, row["values"]["text_seconds"])

    def test_archived_curves(self):
        data = curves()
        self.assertEqual(len(data), 54)
        self.assertNotIn("xs", {size for size, _, _ in data})
        s0 = data["s", "value_gated", 0]
        self.assertEqual(first_hit(s0, 70).stage, "10t")
        self.assertLess(s0[-2].seconds, s0[-1].seconds)
        self.assertIsNone(first_hit(s0, 75))
        raw = read(RESULTS / "value_gated-s0" / "metrics.json")
        end = sum(e["steps"] for e in raw["packed"][:3])
        actual = sum(w["seconds"] for w in raw["models"]["value_gated"]["windows"] if w["step"] <= end)
        self.assertAlmostEqual(first_hit(s0, 60).seconds, actual)
        self.assertEqual([first_hit(data["s", "packed", i], 60).stage for i in range(3)], ["5", "4", "5"])


if __name__ == "__main__":
    unittest.main()
