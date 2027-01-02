"""Check visible answer, content prefix, required stop and strict accuracy separately."""
import json
import unittest
from unittest.mock import patch, Mock

import numpy as np
from tokenizers import Tokenizer, models

from training import data, evaluate
from training.common import END, SPECIALS


class AnswerMetrics(unittest.TestCase):
    def setUp(self):
        chars = list(dict.fromkeys("abcxyz <>?\n.`"))
        self.tok = Tokenizer(models.BPE({s: i for i, s in enumerate(chars)}, []))
        self.tok.add_special_tokens(list(SPECIALS))
        self.eos = data.eos_id(self.tok)
        self.nl = self.tok.token_to_id("\n")
        self.rec = self.record("> a?\n< b.\n> x?\n< y.")
        self.key = ("en", "probe")

    def record(self, text):
        text = "abc\n" + text  # leading > and < alone denote a story on request
        enc = self.tok.encode(text)
        return data.answered(data.Record("en", "probe", 0, text, enc.ids,
                                         [s for s, _ in enc.offsets], "composed"))

    def scored(self, rec, changes):
        gold = np.array([*rec.ids, self.eos])
        guess = gold.copy()
        for index, value in changes.items():
            guess[index] = value
        return np.zeros(rec.size), guess == gold, guess

    def test_correct_content_needs_a_stop_for_reply_credit(self):
        cases = [(self.eos, True, True), (self.nl, True, False),
                 (self.tok.token_to_id("z"), False, False)]
        for token, reply, strict in cases:
            with self.subTest(token=token):
                scores = [self.scored(self.rec, {-1: token})]
                sets = {self.key: [self.rec]}
                with patch.object(evaluate, "score", return_value=scores):
                    results, scored = evaluate.evaluate(Mock(), sets, self.eos, tok=self.tok)
                mean = results["probe/mean"]
                self.assertEqual(mean["accuracy"], (1 + strict) / 2)
                self.assertEqual(mean["content_accuracy"], 1.)
                self.assertEqual(mean["reply_accuracy"], (1 + reply) / 2)
                self.assertEqual(mean["ending_accuracy"], (1 + strict) / 2)
                rows = evaluate.answer_rows(self.tok, sets, scored, self.eos)
                self.assertEqual([r["ending"] for r in rows], ["newline", "eos"])
                self.assertEqual(rows[1]["reply_right"], reply)
                summary = evaluate.by_type(rows)["probe/composed"]
                for key in summary:
                    self.assertEqual(summary[key], results["probe/en"][key])
                json.dumps([rows, results], allow_nan=False)

    def test_bad_content_or_punctuation_cannot_be_rescued(self):
        _, last, _ = self.rec.answers[0]
        for j in (last - 2, self.rec.size - 2):
            scores = [self.scored(self.rec, {j: self.tok.token_to_id("z")})]
            summary = evaluate.summarize([self.rec], scores, newline=self.nl)
            self.assertEqual(summary["content_right"], 1)
            self.assertEqual(summary["reply_right"], 1)
            self.assertEqual(summary["ending_right"], 2)
            self.assertEqual(summary["ending_only_errors"], 0)

    def test_chat_must_end_the_turn(self):
        sets, _ = evaluate.in_layout({self.key: [self.rec]}, self.tok, "chat", 256)
        rec, = sets[self.key]
        _, last, _ = rec.answers[-1]
        self.assertEqual(rec.ids[last - 1], self.tok.token_to_id(END))
        summary = evaluate.summarize([rec], [self.scored(rec, {last - 1: self.nl})], newline=self.nl)
        self.assertEqual(summary["content_accuracy"], 1.)
        self.assertEqual(summary["reply_accuracy"], .5)
        self.assertEqual(summary["accuracy"], .5)

    def test_fenced_block_preserves_internal_line_breaks(self):
        rec = self.record("> a?\n< ```\nx\n```\n> b?\n< y.")
        self.assertEqual(len(rec.answers), 2)
        first, last, _ = rec.answers[0]
        inner = rec.ids.index(self.nl, first, last - 1)
        scores = [self.scored(rec, {inner: self.tok.token_to_id("z"), -1: self.nl})]
        result = evaluate.summarize([rec], scores, newline=self.nl)
        self.assertEqual((result["right"], result["reply_right"], result["content_right"]), (0, 1, 1))

    def test_fused_punctuation_is_content(self):
        rec = self.record("> a?\n< b.\n> x?")
        first, last, line = rec.answers[0]
        del rec.starts[last - 1], rec.ids[last - 1]
        rec.answers = [(first, last - 1, line)]
        result = evaluate.summarize([rec], [self.scored(rec, {last - 2: self.nl})], newline=self.nl)
        self.assertEqual(result["content_right"], 0)
        self.assertEqual(result["endings"], 0)
        self.assertIsNone(result["ending_accuracy"])

    def test_told_and_older_files(self):
        with patch.object(evaluate, "told", return_value=True):
            result = evaluate.summarize([self.rec], [self.scored(self.rec, {})])
        self.assertEqual((result["told"], result["content_right"], result["endings"]), (1, 1, 1))
        legacy = dict(split="valid", type="x", right=True)
        self.assertEqual(evaluate.by_type([legacy, dict(legacy, told=True)]),
                         {"valid/x": {"answers": 1, "right": 1}})

    def test_report_keeps_older_runs_separate(self):
        from training.report import answer_table
        summary = {"accuracy": .25, "content_accuracy": 1., "ending_accuracy": .5, "reply_accuracy": .75}
        old = {"id": "old", "summary": {"results": {"probe/mean": {"accuracy": .25}}}}
        fresh = {"id": "fresh", "summary": {"results": {"probe/mean": summary},
                                            "results_chat": {"valid/mean": summary}}}
        self.assertEqual(answer_table([old]), [])
        rows = answer_table([old, fresh])
        self.assertIn("corpus | probe | 75.0% | 100.0% | 50.0% | 25.0%", rows[-2])
        self.assertIn("chat | valid", rows[-1])

    def test_a_missing_tokenizer_never_assumes_any_wrong_stop_is_a_newline(self):
        result = evaluate.summarize([self.rec], [self.scored(self.rec, {-1: self.nl})])
        self.assertEqual(result["content_right"], 2)
        self.assertEqual(result["reply_right"], 1)
        self.assertEqual(evaluate.newline_id(None), None)
