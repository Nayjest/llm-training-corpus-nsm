"""Checks for the rule and event probe and its default evaluation path."""

import gzip
import json
import re
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from training import common, transfer_bench as probe


class Cases(unittest.TestCase):
    def test_solve_rendered_prompts(self):
        items = list(probe.cases())
        self.assertEqual(len(items), 128 * 6 * 4 * 4)
        self.assertEqual(items, list(probe.cases()))
        cuts = set()
        low = re.compile(r"(under|до|unter|menos de|moins de|lżejsze niż) $")
        for r in items:
            if r["condition"] not in ("source", "reword"):
                continue
            rule, question = r["prompt"].split("\n")
            site, cut, first, again, second = map(int, re.findall(r"\d+", rule))
            self.assertEqual(cut, again)
            cuts.add(cut)
            self.assertEqual(site, r["site"])
            numbers = list(map(int, re.findall(r"\d+", question)))
            numbers.remove(site)
            mass, = numbers
            self.assertNotEqual(cut, mass)
            begins_low = bool(low.search(rule.split(f"{cut} g" if " g" in rule else f"{cut} г")[0]))
            choice = first if (mass < cut) == begins_low else second
            self.assertEqual(f"{choice}.", r["answer"], r)
        self.assertEqual(len(cuts), 128)

    def test_counterfactuals_and_controls(self):
        groups = defaultdict(dict)
        for r in probe.cases(smoke=True):
            groups[r["site"], r["lang"]][r["law"], r["event"], r["condition"]] = r
        for g in groups.values():
            for a, b in probe.CELLS:
                base = g[a, b, "source"]
                law = g[1-a, b, "source"]
                event = g[a, 1-b, "source"]
                same = g[a, b, "reword"]
                self.assertEqual(base["prompt"].split("\n")[1], law["prompt"].split("\n")[1])
                self.assertEqual(base["prompt"].split("\n")[0], event["prompt"].split("\n")[0])
                self.assertNotEqual(base["answer"], law["answer"])
                self.assertNotEqual(base["answer"], event["answer"])
                self.assertNotEqual(base["prompt"], same["prompt"])
                self.assertEqual(base["answer"], same["answer"])
                for c in ("absent", "wrong"):
                    self.assertEqual(g[a, b, c]["prompt"], g[1-a, b, c]["prompt"])
                    self.assertEqual(base["answer"], g[a, b, c]["answer"])
                    self.assertNotEqual(base["prompt"], g[a, b, c]["prompt"])


class Metrics(unittest.TestCase):
    def test_answer_from_source_only(self):
        rows = [dict(r, rank=probe.ANSWERS[r["law"]], exact=None)
                for r in probe.cases(["en"], smoke=True)]
        result = probe.report(rows)
        s = result["rank"]["all"]["source"]
        self.assertEqual(s["accuracy"], .5)
        self.assertEqual(s["law_both"], .5)
        self.assertEqual(s["event_same"], 1)
        self.assertEqual(s["law_same"], 0)
        self.assertEqual(s["event_both"], 0)
        self.assertEqual(s["all_four"], 0)
        self.assertFalse(any(result["exact"]["all"]["source"].values()))

    def test_answer_from_event_only(self):
        rows = [dict(r, rank=probe.ANSWERS[r["event"]], exact="2.")
                for r in probe.cases(["uk"], smoke=True)]
        result = probe.report(rows)
        s = result["rank"]["all"]["source"]
        self.assertEqual(s["accuracy"], .5)
        self.assertEqual(s["law_both"], 0)
        self.assertEqual(s["law_same"], 1)
        self.assertEqual(s["event_both"], .5)
        self.assertEqual(s["all_four"], 0)
        self.assertEqual(result["exact"]["all"]["source"]["event_same"], 1)

    def test_reader_and_translations(self):
        rows = []
        for r in probe.cases(smoke=True):
            pick = r["answer"] if r["condition"] in ("source", "reword") else "1."
            rows.append(dict(r, rank=pick, exact=pick))
        result = probe.report(rows)
        self.assertEqual(result["sources"], 4)
        for mode in ("exact", "rank"):
            s = result[mode]["all"]["source"]
            for field in ("accuracy", "event_both", "law_both", "all_four", "reword_both"):
                self.assertEqual(s[field], 1)
            for c in ("absent", "wrong"):
                self.assertEqual(result[mode]["source_gain"][c]["ci95"], [.5, .5])
        for bad in (rows[:-1], rows + rows[:1], rows[16:]):
            with self.assertRaises(ValueError):
                probe.report(bad)


class Integration(unittest.TestCase):
    def setUp(self):
        self.info = dict(id="example", seed=5, smoke=True, chat_steps=1,
                         dataset=dict(languages=["en", "uk"], version="1"),
                         tokenizer=dict(tokenizer_sha256="hash"))

    def test_chat_tail_smoke_summary_and_report(self):
        from training import report

        def choices(model, tok, prompts, batch):
            return {text: dict(rank="2.", exact=None) for text in prompts}

        summary = {"results": {s: dict(accuracy=.2, bpc=1) for s in ("valid/mean", "probe/mean")}}
        result = {}
        with tempfile.TemporaryDirectory() as d, patch.object(probe, "predict", choices):
            out = Path(d)
            probe.add_to_summary(summary, SimpleNamespace(device="cpu"), None, self.info, out)
            probe.add_to_result(result, summary)
            s = result["transfer"]
            self.assertEqual(s["sources"], 4)
            self.assertEqual(s["translations"], ["en", "uk"])
            self.assertEqual(s["exact"]["coverage"], 0)
            self.assertEqual(s["rank"]["accuracy"], .5)
            with gzip.open(out / "transfer.jsonl.gz", "rt", encoding="utf-8") as f:
                self.assertEqual(probe.report(list(map(json.loads, f)))["rank"], summary["transfer"]["rank"])
            (out / "README.md").write_text("\n".join(report.MARK), encoding="utf-8")
            run = dict(self.info, train_seconds=12, parameters={"total": 123}, summary=summary)
            with patch.object(report, "HERE", out):
                report.readme_runs([run])
            table = (out / "README.md").read_text(encoding="utf-8")
            self.assertIn("en, uk | 4 | rank | 50.00%", table)
            self.assertIn("en, uk | 4 | exact | 0.00%", table)

    def test_weights_without_chat_and_short_context(self):
        summary = {"results": {"keep": True}}
        result = {}
        with tempfile.TemporaryDirectory() as d, patch.object(probe, "predict") as predict:
            out = Path(d)
            probe.add_to_summary(summary, None, None, self.info, out, "best")
            probe.add_to_summary(summary, None, None, dict(self.info, chat_steps=0), out)
            predict.assert_not_called()
            predict.side_effect = probe.Incompatible("short context")
            probe.add_to_summary(summary, None, None, self.info, out)
            probe.add_to_result(result, summary)
            self.assertEqual(summary, {"results": {"keep": True}})
            self.assertEqual(result, {})
            self.assertFalse(list(out.iterdir()))
            predict.side_effect = ValueError("nonfinite model scores")
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                probe.add_to_summary(summary, None, None, self.info, out)


class Inference(unittest.TestCase):
    def test_exact_requires_a_full_turn_and_rank_scores_the_stop(self):
        import torch

        class Tok:
            def token_to_id(self, t):
                return {common.EOS: 0, common.END: 3}[t]

            def encode(self, text, add_special_tokens):
                if text in probe.ANSWERS:
                    return SimpleNamespace(ids=[int(text[0]), 4])
                return SimpleNamespace(ids=[5] * len(text))

            def decode(self, ids):
                return f"{ids[0]}."

        class Model:
            device = "cpu"
            config = SimpleNamespace(max_position_embeddings=512)
            ended = True

            def eval(self):
                pass

            def __call__(self, input_ids, use_cache):
                logits = torch.zeros((*input_ids.shape, 6))
                for i, seq in enumerate(input_ids.tolist()):
                    k = seq.count(5)
                    logits[i, k, 1] = 3
                    logits[i, k, 2] = 2
                    logits[i, k+1, 4] = 3
                    if self.ended or seq[k+1] == 2:
                        logits[i, k+2, 3] = 5
                    else:
                        logits[i, k+2, 0] = 5
                return SimpleNamespace(logits=logits)

        model = Model()
        prompts = ["longer question", "a", "a"]
        rows = probe.predict(model, Tok(), prompts, 2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows["a"]["exact"], "1.")
        self.assertEqual(rows["a"]["rank"], "1.")
        model.ended = False
        rows = probe.predict(model, Tok(), prompts, 1)
        self.assertIsNone(rows["a"]["exact"])
        self.assertEqual(rows["a"]["rank"], "2.")
        with self.assertRaisesRegex(ValueError, "context"):
            probe.predict(model, Tok(), ["x" * 512], 1)
