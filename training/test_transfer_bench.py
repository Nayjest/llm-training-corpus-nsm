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

from training import common, transfer_bench as probe, transfer_steps as steps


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


class Composition(unittest.TestCase):
    def test_six_languages_reuse_identical_stories_and_balance_codes(self):
        primary = list(probe.cases())
        auxiliary = list(steps.cases(primary, probe.ANSWERS))
        self.assertEqual(len(auxiliary), 128*6*4*3)
        prompts = {r["prompt"]: r["answer"] for r in primary if r["condition"] == "source"}
        counts = defaultdict(int)
        for i in range(0, len(auxiliary), 3):
            rule, role, app = auxiliary[i:i+3]
            self.assertEqual(prompts[app["prompt"]], app["answer"])
            self.assertEqual((rule["task"], role["task"], app["task"]), steps.TASKS)
            self.assertEqual(len({r["prompt"] for r in (rule, role, app)}), 3)
            story, rest = app["prompt"].split("\n")
            event = rest.split(".", 1)[0]+"."
            for r in (rule, role):
                self.assertTrue(r["prompt"].startswith(story+"\n"+event+" "))
            site, cut, first, *_ = map(int, re.findall(r"\d+", story))
            numbers = list(map(int, re.findall(r"\d+", event)))
            numbers.remove(site)
            mass, = numbers
            for r in (rule, role):
                self.assertIn(str(cut), r["prompt"].removeprefix(story+"\n"+event))
            low, high = re.findall(r"\(([AB])\)", role["prompt"])
            self.assertEqual({low, high}, {"A", "B"})
            self.assertEqual(role["answer"], f"{low if mass < cut else high}.")
            # Recover the low bin from the same statement and its two known weights.
            self.assertEqual(rule["answer"], app["answer"] if mass < cut else f"{3-int(app['answer'][0])}.")
            counts[app["lang"], first == int(rule["answer"][0]), low, mass < cut, rule["answer"]] += 1
        self.assertEqual(len(counts), 6*2*2*2*2)
        self.assertEqual(set(counts.values()), {32})

    @staticmethod
    def perfect():
        return [dict(r, exact=r["answer"], calibrated=r["answer"])
                for r in steps.cases(probe.cases(["en"], smoke=True), probe.ANSWERS)]

    def test_eligibility_requires_every_prerequisite_in_the_same_unit(self):
        rows = self.perfect()
        # A miss on one prerequisite, then one on an eligible application.
        rows[0]["exact"] = None
        rows[5]["exact"] = None
        got = steps.report(rows)
        for unit, c in got["calibrated"]["all"].items():
            self.assertEqual(c["total"], c["joint"], unit)
            self.assertEqual(c["application_given_both"], 1.)
        for unit, expected in (("items", (16,15,14)), ("law_pairs", (8,7,6)),
                               ("event_pairs", (8,7,7)), ("quartets", (4,3,3))):
            c = got["exact"]["all"][unit]
            self.assertEqual((c["total"], c["both"], c["joint"]), expected)
            self.assertEqual(c["application_given_both"], expected[2]/expected[1])
        for r in rows:
            if r["task"] == "role":
                r["exact"] = None
        for c in steps.report(rows)["exact"]["all"].values():
            self.assertEqual(c["both"], 0)
            self.assertIsNone(c["application_given_both"])
        for bad in (rows[:-1], [*rows, rows[0]]):
            with self.assertRaises(ValueError):
                steps.report(bad)

    def test_correct_components_with_wrong_application_score_zero(self):
        rows = self.perfect()
        for r in rows:
            if r["task"] == "application":
                r["exact"] = None
        for c in steps.report(rows)["exact"]["all"].values():
            self.assertEqual(c["total"], c["both"])
            self.assertEqual(c["application_given_both"], 0)

    def test_blind_bin_answers_never_count_as_role_success(self):
        rows = [dict(r, exact="1.", calibrated="1.") for r in self.perfect()]
        for c in steps.report(rows)["exact"]["all"].values():
            self.assertEqual(c["role"], 0)
            self.assertEqual(c["both"], 0)
        for r in rows:
            if r["task"] == "role":
                r["exact"] = "A."
        fixed = steps.report(rows)["exact"]["all"]
        self.assertEqual(fixed["items"]["application_given_both"], .5)
        for unit in ("event_pairs", "law_pairs", "quartets"):
            self.assertEqual(fixed[unit]["both"], 0)

    def test_ranking_normalizes_length_and_subtracts_the_empty_user(self):
        self.assertEqual(steps.calibrated([-5,-7], [-4,-3], [3,3], probe.ANSWERS), "1.")
        self.assertEqual(steps.calibrated([-5,-7], [-2,-6], [3,3], probe.ANSWERS), "2.")
        self.assertIsNone(steps.calibrated([-5,-7], [-2,-5], [3,2], probe.ANSWERS))


class Integration(unittest.TestCase):
    def setUp(self):
        self.info = dict(id="example", seed=5, smoke=True, chat_steps=1,
                         dataset=dict(languages=["en", "uk"], version="1"),
                         tokenizer=dict(tokenizer_sha256="hash"))

    def test_chat_tail_smoke_summary_and_report(self):
        from training import report

        def choices(model, tok, prompts, batch, candidates=probe.ANSWERS):
            return {text: dict(rank=candidates[1], exact=None,
                               logp=[-4., -1.] if text == "" and candidates == steps.LETTERS else [-2., -1.])
                    for text in prompts}

        summary = {"results": {s: dict(accuracy=.2, bpc=1) for s in ("valid/mean", "probe/mean")}}
        result = {}
        tok = SimpleNamespace(encode=lambda *args, **kw: SimpleNamespace(ids=[1, 2]))
        with tempfile.TemporaryDirectory() as d, patch.object(probe, "predict", choices):
            out = Path(d)
            probe.add_to_summary(summary, SimpleNamespace(device="cpu"), tok, self.info, out)
            probe.add_to_result(result, summary)
            s = result["transfer"]
            self.assertEqual(s["sources"], 4)
            self.assertEqual(s["translations"], ["en", "uk"])
            self.assertEqual(s["exact"]["coverage"], 0)
            self.assertEqual(s["rank"]["accuracy"], .5)
            with gzip.open(out / "transfer.jsonl.gz", "rt", encoding="utf-8") as f:
                self.assertEqual(probe.report(list(map(json.loads, f)))["rank"], summary["transfer"]["rank"])
            with gzip.open(out / "steps_transfer.jsonl.gz", "rt", encoding="utf-8") as f:
                rows = list(map(json.loads, f))
                details = steps.report(rows)
                self.assertEqual({r["calibrated"] for r in rows if r["task"] == "role"}, {"A."})
                self.assertEqual({r["calibrated"] for r in rows if r["task"] != "role"}, {None})
            self.assertEqual(details["calibrated"]["all"], s["composition"]["calibrated"])
            self.assertIsNone(s["composition"]["exact"]["items"]["application_given_both"])
            self.assertEqual(summary["transfer"]["composition"]["extra_prompts"], 66)
            (out / "README.md").write_text("\n".join(report.MARK), encoding="utf-8")
            run = dict(self.info, train_seconds=12, parameters={"total": 123}, summary=summary)
            with patch.object(report, "HERE", out):
                report.readme_runs([run])
            table = (out / "README.md").read_text(encoding="utf-8")
            self.assertIn("en, uk | 4 | rank | 50.00%", table)
            self.assertIn("en, uk | 4 | exact | 0.00%", table)
            self.assertIn("calibrated | 0/32 | 16/32 | 0/32 | — (0 eligible)", table)
            self.assertIn("differ from raw rank", table)
            self.assertEqual(table.count("| calibrated |"), 1)

    def test_long_auxiliary_prompt_does_not_remove_original_suite(self):
        def choices(model, tok, prompts, batch, candidates=probe.ANSWERS):
            rows = {text: dict(rank="1.", exact=None, logp=[-1., -2.]) for text in prompts}
            if "" in rows:
                raise probe.Incompatible("auxiliary question too long")
            return rows

        with tempfile.TemporaryDirectory() as d, patch.object(probe, "predict", choices):
            summary = {}
            probe.add_to_summary(summary, SimpleNamespace(device="cpu"), None, self.info, Path(d))
            self.assertEqual(summary["transfer"]["rows"], 128)
            self.assertNotIn("composition", summary["transfer"])
            self.assertTrue((Path(d)/"transfer.jsonl.gz").is_file())

    def test_broken_auxiliary_question_keeps_main_results(self):
        items = list(probe.cases(["en"], smoke=True))
        items[0]["prompt"] += " Changed."
        answers = {r["prompt"]: dict(rank="1.", exact=None, logp=[-1., -2.]) for r in items}
        with tempfile.TemporaryDirectory() as d, patch.object(probe, "predict", return_value=answers):
            path = Path(d)/"transfer.jsonl.gz"
            score = probe.evaluate(SimpleNamespace(device="cpu"), None, self.info, path, items)
            self.assertEqual(score["rows"], 64)
            self.assertEqual(score["composition_skipped"], "unexpected application question")
            self.assertTrue(path.is_file())
            self.assertFalse((Path(d)/"steps_transfer.jsonl.gz").exists())

    def test_bad_grid_skips_diagnostic_but_invalid_model_scores_raise(self):
        def choices(model, tok, prompts, batch, candidates=probe.ANSWERS):
            return {p: dict(rank=candidates[0], exact=None, logp=[-1., -2.]) for p in prompts}

        model = SimpleNamespace(device="cpu")
        tok = SimpleNamespace(encode=lambda *args, **kw: SimpleNamespace(ids=[1, 2]))
        items = list(probe.cases(["en"], smoke=True))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"transfer.jsonl.gz"
            incomplete = list(steps.cases(items, probe.ANSWERS))[:-1]
            with patch.object(probe, "predict", choices), patch.object(steps, "cases", return_value=incomplete):
                result = probe.evaluate(model, tok, self.info, path, items)
                self.assertEqual(result["composition_skipped"], "incomplete composition grid")
                self.assertEqual(result["rows"], 64)
            main = choices(model, tok, (r["prompt"] for r in items), 16)
            with patch.object(probe, "predict", side_effect=[main, ValueError("nonfinite model scores")]):
                with self.assertRaisesRegex(ValueError, "nonfinite"):
                    probe.evaluate(model, tok, self.info, path, items)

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
