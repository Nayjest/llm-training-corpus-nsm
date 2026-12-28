"""Small CPU checks for data isolation, the grouped objective and paired evaluation."""

from __future__ import annotations

import math
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch

from training.model import build

from experiments.gated.intelligence.evaluation import audit, paired, panels, polar, summarize_groups
from experiments.gated.intelligence.groups import ANSWERS, LABELS, LANGS, RELATIONS, TEST, TRAIN, generate
from experiments.gated.intelligence.objective import Encoded, collate, group_results, objective, schedule, scores
from experiments.gated.intelligence.run import parse_args, run


class GroupTests(unittest.TestCase):
    def test_splits_and_translations(self):
        train = generate("train", 96)
        test = generate("test", 48)
        self.assertEqual(train, generate("train", 96))
        for groups, n in ((train, 96), (test, 48)):
            self.assertEqual(Counter(g.key for g in groups).most_common(), [(g.key, 4) for g in groups[::4]])
            self.assertEqual(len(set(p for g in groups for p in g.prompts())), n * 12)
            self.assertEqual(Counter((g.lang, g.relation) for g in groups),
                             {(lang, rel): n // 3 for lang in LANGS for rel in RELATIONS})
            for i in range(0, len(groups), 4):
                variants = groups[i:i + 4]
                self.assertEqual(tuple(g.lang for g in variants), LANGS)
                self.assertEqual(len({(g.key, g.facts, g.choices) for g in variants}), 1)
        for extract in (lambda g: [g.key], lambda g: g.facts, lambda g: g.prompts(),
                        lambda g: [g.target], lambda g: [c for c, _ in g.facts],
                        lambda g: [n for _, n in g.facts]):
            self.assertTrue({x for g in train for x in extract(g)}.isdisjoint(x for g in test for x in extract(g)))
        for lang in LANGS:
            a, b = TRAIN[lang], TEST[lang]
            self.assertTrue(set((a.rule, a.fact, a.choice, *a.questions, a.instruction)).isdisjoint(
                (b.rule, b.fact, b.choice, *b.questions, b.instruction)))

    def test_possible_worlds_and_minimal_change(self):
        for split in ("train", "test"):
            for g in generate(split, 24, seed=7):
                self.assertEqual(len(dict(g.facts)), 4)
                rows = list(g.rows())
                self.assertEqual(tuple(r["answer"] for r in rows), ANSWERS[g.lang])
                self.assertEqual(tuple(r["label"] for r in rows), LABELS)
                lines = list(zip(*(p.splitlines() for p in g.prompts()), strict=True))
                self.assertEqual([len(set(x)) for x in lines], [1, 1, 3, 1, 1])
                for pair, expected in zip(g.choices, (2, 0, 1), strict=True):
                    self.assertEqual(len(set(pair)), 2)
                    values = [dict(g.facts)[c] for c in pair]
                    op = {"equal": int.__eq__, "above": int.__gt__, "below": int.__lt__}[g.relation]
                    self.assertEqual(sum(op(n, g.target) for n in values), expected)

    def test_default_schedule_uses_all_groups_once(self):
        train = [SimpleNamespace(group=g) for g in generate("train", 96)]
        plan = schedule(train, 96, 3)
        self.assertEqual(plan, schedule(train, 96, 3))
        self.assertNotEqual(plan, schedule(train, 96, 4))
        self.assertCountEqual([id(x) for batch in plan for x in batch], [id(x) for x in train])
        for batch in plan:
            self.assertEqual([x.group.lang for x in batch], list(LANGS))
            self.assertEqual(len({x.group.key for x in batch}), 4)
        with self.assertRaises(ValueError):
            schedule(train[:-1], 96, 3)


class ObjectiveTests(unittest.TestCase):
    def test_control_and_column_contrast(self):
        raw = torch.tensor([[[-1., -2., -4.]] * 3], requires_grad=True)
        loss, ce, contrast = objective(raw, 0.0)
        self.assertEqual(loss.item(), ce.item())
        self.assertAlmostEqual(contrast.item(), math.log(3), places=6)
        control, = torch.autograd.grad(loss, raw)
        treatment, = torch.autograd.grad(objective(raw, 0.1)[0], raw)
        self.assertEqual(control.count_nonzero(), 3)
        self.assertEqual(treatment.count_nonzero(), 9)
        self.assertTrue((treatment[0][~torch.eye(3, dtype=torch.bool)] > 0).all())
        self.assertLess(objective(raw + torch.eye(3), 0.1)[2], contrast)

    @torch.no_grad()
    def test_shift_mask_and_multi_token_answers_match_full_model(self):
        cfg = {"model": dict(arch="value_gated", hidden_size=32, layers=2, heads=2, kv_heads=2,
                             head_dim=16, ffn=64, context=32, rope_theta=10000., tie_embeddings=True)}
        model = build(cfg, 48, 0, 0).eval()
        r = Encoded(generate("train", 1)[0], [[0, 12], [0, 11, 12], [0, 22, 33, 12]],
                    [[12, 4], [14, 4], [14, 17, 18, 4]])
        matrix, exact = scores(model, collate([r], 0, 32, "cpu"))
        for i, p in enumerate(r.prompts):
            for j, a in enumerate(r.answers):
                pred = model(torch.tensor([p + a[:-1]]), use_cache=False).logits[0, len(p) - 1:]
                expected = pred.log_softmax(-1)[torch.arange(len(a)), a].mean()
                torch.testing.assert_close(matrix[0, i, j], expected)
                self.assertEqual(exact[0, i, j].item(), pred.argmax(-1).tolist() == a)
        with self.assertRaises(ValueError):
            collate([r], 0, 2, "cpu")

    def test_whole_group_needs_all_three_and_ties_fail(self):
        records = [SimpleNamespace(group=g) for g in generate("test", 1)[:2]]
        logits = torch.stack([torch.eye(3), torch.zeros(3, 3)])
        hits = torch.stack([torch.eye(3), torch.diag(torch.tensor([1, 1, 0]))]).bool()
        summary = summarize_groups(group_results(records, logits, hits))
        self.assertEqual(summary["whole"]["passed"], 1)
        self.assertEqual(summary["forced_whole"]["passed"], 1)
        self.assertEqual(summary["yes_no_pair"]["passed"], 2)
        self.assertEqual(summary["exact"]["passed"], 5)
        self.assertEqual(summary["by_label"]["unknown"]["passed"], 1)


class EvaluationTests(unittest.TestCase):
    def test_archive_and_current_panels(self):
        archived = audit()
        self.assertEqual(archived["version"], "0.23.0")
        self.assertEqual(archived["questions"], {"yes": 23, "no": 45})
        self.assertEqual((archived["value_gated"]["all"], archived["packed"]["all"]), (266, 314))
        sample = panels(1)
        self.assertEqual([len(rows) for rows in sample.values()], [4, 4])
        self.assertTrue(all(map(polar, sample["polar"])))
        self.assertFalse(any(map(polar, sample["rest"])))

    def test_retention_and_regressions(self):
        delta = paired([True, True, False], [True, False, True])
        self.assertEqual((delta["won"], delta["lost"], delta["delta_pp"]), (1, 1, 0))
        self.assertEqual(delta["retained"]["rate"], 0.5)
        self.assertIsNone(paired([False], [True])["retained"]["rate"])
        with self.assertRaises(ValueError):
            paired([True], [False, True])

    def test_local_smoke_when_available(self):
        root = Path(__file__).resolve().parents[3] / "training/checkpoints/_smoke"
        export = next(root.glob("*tiny-chat*/final"), None)
        if export is None:
            self.skipTest("no local tiny chat export")
        base = ["--export", str(export)]
        self.assertEqual(parse_args(base).steps, 96)
        report = run(parse_args(base + ["--smoke"]))
        arms = report["arms"]
        self.assertEqual(arms["baseline"]["synthetic"]["whole"]["total"], 12)
        polar_score = arms["baseline"]["polar"]
        self.assertEqual(polar_score["yes"]["total"] + polar_score["no"]["total"], 4)
        self.assertTrue(report["weights_sha256"])
        a, b = (arms[k]["training"] for k in ("control", "contrast"))
        self.assertEqual(a["budget"], b["budget"])
        self.assertEqual(a["budget"]["steps"], 2)
        self.assertEqual(a["ce_first_last"][0], b["ce_first_last"][0])
        self.assertEqual(a["contrast_first_last"][0], b["contrast_first_last"][0])
        self.assertEqual(a["weight"], 0)
        self.assertGreater(b["weight"], 0)


if __name__ == "__main__":
    unittest.main()
