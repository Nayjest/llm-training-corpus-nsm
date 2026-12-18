"""The skill stream (`data.SkillStream`) and its evaluation (`evaluate.skills`):
the split by a canonical key, fresh records each epoch at their share of
the rows, the schedule's hook; and a whole run on the CPU.

    python -m unittest training.test_skills
    NSM_TRAIN_SMOKE=1 python -m unittest training.test_skills.Smoke    # a tiny run on the CPU, about a minute
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from training import common, data, evaluate, tokenizer
from training.common import SMOKE

LANGS = ["en", "uk"]
CONTEXT = 128
EOS = 0


def tok():
    return tokenizer.load(tokenizer.name_of(8192, common.stats()["version"]))


def stream(**kw) -> data.SkillStream:
    t = kw.pop("tok", None) or tok()
    return data.SkillStream(t, kw.pop("langs", LANGS), kw.pop("context", CONTEXT), data.eos_id(t),
                            kw.pop("seed", 0), kw.pop("share", 0.05), **kw)


class Keys(unittest.TestCase):
    def test_symmetric_operands_share_a_key(self):
        a = data.canonical_key({"kind": "add_column", "expr": "41+86", "variant": 3})
        b = data.canonical_key({"kind": "add_column", "expr": "86+41", "variant": 0})
        self.assertEqual(a, b)
        self.assertEqual(data.canonical_key({"kind": "gcd_small", "expr": "gcd(153,62)"}),
                         data.canonical_key({"kind": "gcd_small", "expr": "gcd(62,153)"}))

    def test_order_that_matters_is_kept(self):
        self.assertNotEqual(data.canonical_key({"kind": "sub_column", "expr": "98-12"}),
                            data.canonical_key({"kind": "sub_column", "expr": "12-98"}))
        self.assertNotEqual(data.canonical_key({"kind": "reverse_seq", "seq": (1, 2, 3)}),
                            data.canonical_key({"kind": "reverse_seq", "seq": (3, 2, 1)}))

    def test_the_wording_is_no_part_of_the_key(self):
        gens = data.Symbolic()
        en, en_key = gens.draw("add_column", random.Random(1), "en", "train")
        uk, uk_key = gens.draw("add_column", random.Random(1), "uk", "train")
        self.assertNotEqual(en, uk)
        self.assertEqual(en_key, uk_key)
        self.assertNotIn("variant", en_key)

    def test_a_sixteenth_is_held_out(self):
        keys = [data.canonical_key({"kind": "x", "value": i}) for i in range(16_000)]
        share = sum(map(data.is_test, keys)) / len(keys)
        self.assertAlmostEqual(share, 1 / 16, delta=0.006)


class Stream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tok()
        cls.s = stream(tok=cls.tok)

    def test_every_kind_and_the_tables_of_facts(self):
        from nsm.core import symbolic
        self.assertEqual(self.s.kinds, tuple(symbolic.KINDS))
        self.assertLessEqual({"count_up", "powers_two", "bytes_of_char"}, self.s.facts)
        self.assertNotIn("add_column", self.s.facts)

    def test_no_held_out_problem_is_drawn_for_training(self):
        rng = random.Random(3)
        for kind in self.s.kinds:
            for _ in range(200):
                _, _, key = self.s.draw(kind, rng, "train")
                self.assertTrue(kind in self.s.facts or not data.is_test(key), (kind, key))
            for _ in range(20):
                _, _, key = self.s.draw(kind, rng, "test")
                self.assertTrue(kind in self.s.facts or data.is_test(key), (kind, key))

    def test_held_out_texts_never_come_in_training(self):
        tests = self.s.tests(64)
        held = {(r.lang, r.text) for kind, recs in tests.items() if kind not in self.s.facts for r in recs}
        rng = random.Random(5)
        trained = self.s.records(rng, 300_000, self.s.schedule.weights())
        self.assertGreater(len(trained), 3000)
        self.assertFalse(held & {(r.lang, r.text) for r in trained})

    def test_records_follow_the_weights(self):
        recs = self.s.records(random.Random(0), 20_000, {"add_column": 3.0, "copy_digits": 1.0})
        kinds = [r.type for r in recs]
        self.assertEqual(set(kinds), {"add_column", "copy_digits"})
        self.assertAlmostEqual(kinds.count("add_column") / len(kinds), 0.75, delta=0.05)
        self.assertEqual({r.lang for r in recs}, set(LANGS))

    def test_tests_are_fixed_and_their_answers_whole(self):
        a, b = self.s.tests(8), stream(tok=self.tok, seed=9).tests(8)
        self.assertEqual({k: [r.text for r in v] for k, v in a.items()},
                         {k: [r.text for r in v] for k, v in b.items()})
        self.assertEqual([r.lang for r in a["add_column"][:4]], ["en", "uk", "en", "uk"])
        for recs in a.values():
            for r in recs:
                self.assertEqual(len(r.answers), r.text.count("\n< "))     # one for each turn
                first, last, _ = r.answers[-1]
                self.assertEqual(last, len(r.ids) + 1)          # to the end, <|endoftext|> included
                self.assertEqual(self.tok.decode(r.ids[first:]).strip(), r.text.rsplit("\n< ", 1)[1])

    def test_an_answer_of_several_lines_is_one_block(self):
        text = "> Repeat exactly: One digit per line: 3 9 8\n< 3\n9\n8."
        enc = self.tok.encode(text, add_special_tokens=False)
        r = data.blocks(data.Record("en", "skills", 0, text, enc.ids, [s for s, _ in enc.offsets], "copy_newline"))
        self.assertEqual(len(r.answers), 1)
        first, last, line = r.answers[0]
        self.assertEqual(line, 1)
        self.assertEqual(last, len(enc.ids) + 1)
        self.assertEqual(self.tok.decode(enc.ids[first:]).strip(), "3\n9\n8.")
        corpus = data.answered(data.Record("en", "skills", 0, text, enc.ids, [s for s, _ in enc.offsets]))
        self.assertLess(corpus.answers[0][1], last)           # the corpus's rule takes its first line only


class Rows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tok()
        cls.s = stream(tok=cls.tok, share=0.2)
        cls.corpus = torch.arange(40 * CONTEXT, dtype=torch.int32).reshape(40, CONTEXT) + 10_000

    def test_the_share_of_rows(self):
        self.assertEqual(self.s.rows_for(40), 10)              # 10 of 50: a fifth
        self.assertEqual(stream(tok=self.tok, share=0.0087).rows_for(1200), 11)

    def test_mixed_keeps_the_corpus_in_order(self):
        out, at = self.s.mixed(self.corpus, 0)
        self.assertEqual(out.shape, (50, CONTEXT))
        self.assertEqual(int(at.sum()), 10)
        self.assertTrue(torch.equal(out[~at], self.corpus))
        skill = out[at]
        self.assertTrue((skill[:, 0] == self.s.eos).all())
        self.assertGreater(float((skill >= 0).float().mean()), 0.75)   # packed: 0.96 at 512 tokens

    def test_each_epoch_reads_fresh_records_and_a_run_repeats(self):
        a, at_a = self.s.mixed(self.corpus, 0)
        b, at_b = self.s.mixed(self.corpus, 1)
        again, _ = stream(tok=self.tok, share=0.2).mixed(self.corpus, 0)
        self.assertTrue(torch.equal(a, again))
        self.assertFalse(torch.equal(a[at_a], b[at_b]))
        other, _ = stream(tok=self.tok, share=0.2, seed=1).mixed(self.corpus, 0)
        self.assertFalse(torch.equal(a, other))

    def test_layouts_read_skills_in_chat_and_never_plain(self):
        if self.tok.token_to_id("<|user|>") is None:
            self.skipTest("a tokenizer without the chat template")
        s = stream(tok=self.tok, share=0.2)
        rows = s.rows(4, 0, {"chat": 1.0, "plain": 1.0})
        self.assertIn(self.tok.token_to_id("<|assistant|>"), set(rows.flatten().tolist()))
        self.assertIsNotNone(s.rows(2, 1, {"plain": 1.0}))       # plain alone: the corpus layout

    def test_resumed_stream_draws_by_the_weights_it_drew_by(self):
        s = stream(tok=self.tok, share=0.2)
        s.rows(2, 0)
        again = stream(tok=self.tok, share=0.2, state=s.state())
        self.assertEqual(again.drawn, s.drawn)


class Schedule(unittest.TestCase):
    def test_uniform(self):
        w = data.Uniform(("a", "b", "c", "d")).weights()
        self.assertEqual(set(w.values()), {0.25})

    def test_the_hook(self):
        seen = []

        class Gated(data.Uniform):
            name = "test-gated"

            def update(self, step, accuracy):
                seen.append((step, dict(accuracy)))

            def weights(self):
                return {k: (0.0 if any(a.get(k, 0) >= 0.9 for _, a in seen) else 1.0) for k in self.kinds}

        data.SCHEDULES["test-gated"] = Gated
        try:
            s = stream(schedule="test-gated", kinds=["add_column", "copy_digits"])
            s.seen(250, {"add_column": 0.95, "copy_digits": 0.4})
            s.seen(500, {"add_column": 0.97, "copy_digits": 0.92})
            self.assertEqual(s.passed, {"add_column": 250, "copy_digits": 500})
            self.assertEqual(seen[0], (250, {"add_column": 0.95, "copy_digits": 0.4}))
            s.seen(750, {"add_column": 0.5, "copy_digits": 0.1})
            self.assertEqual(s.passed, {"add_column": 250, "copy_digits": 500})   # the first pass stays
        finally:
            del data.SCHEDULES["test-gated"]

    def test_a_bad_config_is_refused(self):
        with self.assertRaises(ValueError):
            stream(share=0)
        with self.assertRaises(ValueError):
            stream(schedule="learning-progress")
        with self.assertRaises(ValueError):
            stream(kinds=["no_such_skill"])


class Evaluation(unittest.TestCase):
    def test_skills_counts_whole_answers(self):
        recs = {}
        for kind, texts in {"a": ["> q\n< 1 2.", "> q\n< 3 4."], "b": ["> q\n< 5.", "> q\n< 6."]}.items():
            recs[kind] = []
            for i, text in enumerate(texts):
                r = data.Record("en" if i == 0 else "uk", "skills", i, text, [1, 2, 3, 4, 5], [0, 2, 4, 6, 8], kind)
                r.answers = [(3, 6, 1)]
                recs[kind].append(r)
        ok = [np.array([True] * 6), np.array([True] * 5 + [False]),   # a: the second misses its <|endoftext|>
              np.array([True] * 6), np.array([True] * 6)]
        real = evaluate.score
        evaluate.score = lambda model, rs, eos: [(np.zeros(6), o, np.zeros(6, dtype=int)) for o in ok]
        try:
            found = evaluate.skills(torch.nn.Linear(1, 1), recs, EOS, facts={"b"})
        finally:
            evaluate.score = real
        self.assertEqual(found["kinds"]["a"], {"records": 2, "right": 1, "accuracy": 0.5, "fact": False})
        self.assertEqual(found["kinds"]["b"]["accuracy"], 1.0)
        self.assertTrue(found["kinds"]["b"]["fact"])
        self.assertEqual((found["passed"], found["total"], found["mean"]), (1, 2, 0.75))
        self.assertEqual(found["by_lang"], {"en": 1.0, "uk": 0.5})

    def test_skills_on_a_tiny_model(self):
        from training.model import build
        t = tok()
        cfg = {"model": {"arch": "qwen3", "hidden_size": 32, "layers": 1, "heads": 2, "kv_heads": 2,
                         "head_dim": 16, "ffn": 64, "context": CONTEXT, "rope_theta": 10000.0,
                         "tie_embeddings": True}}
        model = build(cfg, t.get_vocab_size(), data.eos_id(t), 0)
        s = stream(tok=t, kinds=["add_column", "count_up"])
        found = evaluate.skills(model, s.tests(4), data.eos_id(t), s.facts)
        self.assertEqual(found["total"], 2)
        self.assertEqual(found["kinds"]["add_column"]["records"], 4)
        self.assertTrue(found["kinds"]["count_up"]["fact"])
        self.assertTrue(model.training)


TINY = """name = "qwen3-skills-tiny"

[model]
arch = "qwen3"
hidden_size = 32
layers = 1
heads = 2
kv_heads = 2
head_dim = 16
ffn = 64
context = 512
rope_theta = 10000.0
tie_embeddings = true

[data]
languages = ["en", "uk"]
vocab = 8192

[train]
epochs = 1
batch = 8
lr = 3e-3
min_lr = 0.0
warmup = 5
decay = 0.2
weight_decay = 0.1
betas = [0.9, 0.95]
clip = 1.0
log_every = 5
eval_every = 1
eval_steps = 20
eval_types = true

[skills]
share = 0.2
"""


@unittest.skipUnless(os.environ.get("NSM_TRAIN_SMOKE"), "a whole run on the CPU: NSM_TRAIN_SMOKE=1")
class Smoke(unittest.TestCase):
    def test_a_tiny_run_on_the_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "qwen3-skills-tiny.toml"
            config.write_text(TINY, encoding="utf-8")
            env = {**os.environ, "PYTHONPATH": str(common.REPO), "PYTHONIOENCODING": "utf-8",
                   "CUDA_VISIBLE_DEVICES": ""}
            done = subprocess.run([sys.executable, "-m", "training.train", str(config), "--smoke", "--force",
                                   "--cpu"], cwd=common.REPO, env=env, capture_output=True, text=True,
                                  encoding="utf-8")
            self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-3000:])
        self.assertIn("skills: ", done.stdout)
        folder = max(SMOKE.glob("*_qwen3-skills-tiny_*"), key=lambda p: p.stat().st_mtime)
        info = common.read_json(folder / "run.json")
        skills = info["dataset"]["skills"]
        self.assertEqual(info["result"]["skills"]["total"], len(skills["kinds"]))
        self.assertAlmostEqual(skills["token_share"], 0.2, delta=0.05)
        self.assertEqual(info["dataset"]["weights"], {"symbolic": 0})
        rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        evals = [r for r in rows if r["kind"] == "eval"]
        self.assertTrue(evals and all("skills" in r for r in evals))
        self.assertEqual(set(evals[-1]["skills"]["accuracy"]), set(skills["kinds"]))
        summary = common.read_json(folder / "eval" / f"d{info['dataset']['version']}" / "summary.json")
        self.assertEqual(summary["skills"]["total"], len(skills["kinds"]))
        print(done.stdout[-2500:])


if __name__ == "__main__":
    unittest.main()
