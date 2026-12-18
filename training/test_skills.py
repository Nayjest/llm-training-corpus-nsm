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
from unittest import mock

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


class Profiles(unittest.TestCase):
    OPTIONS = {"even": {}, "rising": {"rise_from": 0.25}, "late": {"phase_share": 0.8}, "blocks": {"blocks": 10}}

    def test_every_profile_averages_its_mean(self):
        at = np.linspace(0, 1, 100_001)
        for profile, options in self.OPTIONS.items():
            cum = data.before(profile, 0.3, at, options)
            self.assertAlmostEqual(cum[0], 0.0, places=9)
            self.assertAlmostEqual(cum[-1], 0.3, places=9, msg=profile)
            share = np.diff(cum) / np.diff(at)
            self.assertGreaterEqual(share.min(), -1e-9, profile)
            self.assertLessEqual(share.max(), data.peak(profile, 0.3, options) + 1e-6, profile)

    def test_the_shapes(self):
        at = np.linspace(0, 1, 100_001)
        share = lambda p: np.diff(data.before(p, 0.3, at, self.OPTIONS[p])) / np.diff(at)
        rising = share("rising")
        self.assertAlmostEqual(rising[0], 0.075, places=3)                 # a quarter of the mean
        self.assertAlmostEqual(rising[-1], 0.525, places=3)                # 1.75 of it
        late = share("late")
        start = 1 - 0.3 / 0.8
        self.assertEqual(late[at[1:] < start - 1e-3].max(), 0.0)
        self.assertAlmostEqual(late[at[1:] > start + 1e-3].min(), 0.8, places=6)
        blocks = share("blocks") > 0.5
        self.assertEqual(int(np.diff(blocks.astype(int)).clip(0).sum()), 10)  # ten blocks
        self.assertFalse(blocks[0] or blocks[-1])                           # text first and last


class Plans(unittest.TestCase):
    def test_every_corpus_row_and_every_skill_row_has_its_place(self):
        text = [100, 120, 90]
        for profile, options in Profiles.OPTIONS.items():
            plan = data.Plan(text, 140, profile, options, chunks=4)
            self.assertEqual(sum(plan.skill_rows(e) for e in range(3)), 140, profile)
            for e in range(3):
                at = plan.at(e)
                self.assertEqual(len(at) - int(at.sum()), text[e], profile)
                self.assertEqual(int(at.sum()), plan.skill_rows(e))
                parts = plan.parts(e)
                self.assertEqual(sum(n for n, _ in parts), plan.skill_rows(e))
                self.assertLessEqual(len(parts), 4)
                self.assertEqual([w for _, w in parts], sorted(w for _, w in parts))
        big = data.Plan([50_000], 30_000, chunks=2, part_rows=8192)
        self.assertEqual([n for n, _ in big.parts(0)], [7500] * 4)        # a part holds at most 8,192 rows

    def test_where_the_skill_rows_go(self):
        text = [1000] * 10
        even = data.Plan(text, 5000, "even")
        self.assertEqual({even.skill_rows(e) for e in range(10)}, {500})
        late = data.Plan(text, 5000, "late", {"phase_share": 0.8})
        self.assertEqual([late.skill_rows(e) for e in range(6)], [0] * 6)
        rising = [data.Plan(text, 5000, "rising").skill_rows(e) for e in range(10)]
        self.assertEqual(rising, sorted(rising))
        blocks = data.Plan(text, 5000, "blocks", {"blocks": 5})
        runs = np.diff(np.concatenate([[0], blocks.is_skill.astype(int), [0]]))
        self.assertEqual(int((runs == 1).sum()), 5)                       # five unbroken blocks

    def test_a_profile_that_would_stop_the_corpus_is_refused(self):
        with self.assertRaises(ValueError):
            data.Plan([100], 150, "rising")                    # 0.6 on average, 1.05 at the end
        with self.assertRaises(ValueError):
            data.Plan([100], 900, "late", {"phase_share": 0.8})   # 0.9 on average
        with self.assertRaises(ValueError):
            data.Plan([100], 50, "uphill")


class Ordering(unittest.TestCase):
    def test_depths(self):
        needs = {"a": (), "b": ("a",), "c": ("a", "b"), "d": ("x",)}
        self.assertEqual(data.depths(("a", "b", "c", "d"), needs), {"a": 0, "b": 1, "c": 2, "d": 0})

    def test_easier_skills_first_and_none_ever_cut(self):
        gens = data.Symbolic()
        kinds = tuple(gens.kinds)
        o = data.Ordered(kinds, options={"warmup": 0.3, "floor": 0.1}, needs=gens.needs)
        uniform = 1 / len(kinds)
        first = [k for k in kinds if o.depth[k] == 0]
        deepest = max(o.depth.values())
        self.assertTrue(first and deepest >= 3)
        for at in np.linspace(0, 1, 201):
            w = o.weights(float(at))
            self.assertAlmostEqual(sum(w.values()), 1.0)
            for k in kinds:
                if at >= o.start[k]:                         # in: never below its uniform share (F17)
                    self.assertGreaterEqual(w[k], uniform - 1e-12, (k, at))
            if at >= 0.3:
                self.assertEqual({round(v, 12) for v in w.values()}, {round(uniform, 12)})
        early = o.weights(0.0)
        self.assertTrue(all(early[k] > uniform for k in first))
        self.assertTrue(all(early[k] < uniform for k in kinds if o.depth[k] == deepest))


class Records(unittest.TestCase):
    """A stream sized by records per skill and laid out by a plan."""

    KINDS = ["add_column", "copy_digits", "div_steps", "count_up"]

    @classmethod
    def setUpClass(cls):
        cls.tok = tok()
        cls.corpus = torch.arange(40 * CONTEXT, dtype=torch.int32).reshape(40, CONTEXT) + 10_000

    def make(self, **kw):
        s = stream(tok=self.tok, share=None, records=kw.pop("records", 60), kinds=kw.pop("kinds", self.KINDS), **kw)
        s.plan_run([40, 40])
        return s

    def test_the_records_set_the_skill_rows(self):
        s = self.make()
        self.assertGreater(s.per_row, 1.5)
        self.assertEqual(s.plan.skills, round(60 * 4 / s.per_row))
        self.assertEqual(s.rows_for(40, 0) + s.rows_for(40, 1), s.plan.skills)

    def test_mixed_follows_the_plan_and_counts_the_records(self):
        s = self.make(profile="late", options={"phase_share": 0.8}, records=30)
        out0, at0 = s.mixed(self.corpus, 0)
        out1, at1 = s.mixed(self.corpus, 1)
        self.assertTrue(torch.equal(at0, s.plan.at(0)) and torch.equal(at1, s.plan.at(1)))
        self.assertTrue(torch.equal(out1[~at1], self.corpus))
        self.assertEqual(int(at0.sum()), 0)                       # the phase is in the second half
        self.assertTrue((out1[at1][:, 0] == s.eos).all())
        done = s.trained(1, int(at1.sum()))
        self.assertEqual(done["rows"], s.plan.skills)
        self.assertAlmostEqual(sum(done["records"].values()) / done["rows"], s.per_row, delta=0.25 * s.per_row)
        self.assertTrue(all(n > 0 for n in done["records"].values()))
        half = s.trained(1, int(at1.sum()) // 2)
        self.assertLess(sum(half["records"].values()), sum(done["records"].values()))
        again, _ = self.make(profile="late", options={"phase_share": 0.8}, records=30).mixed(self.corpus, 1)
        self.assertTrue(torch.equal(out1, again))

    def test_the_first_pass_keeps_its_records(self):
        s = self.make()
        s.seen(250, {"add_column": 0.95, "copy_digits": 0.2}, {"rows": 10, "records": {"add_column": 120}})
        self.assertEqual((s.passed, s.passed_records), ({"add_column": 250}, {"add_column": 120}))
        resumed = stream(tok=self.tok, share=None, records=60, kinds=self.KINDS, state=s.state())
        self.assertEqual(resumed.passed_records, {"add_column": 120})

    def test_an_ordered_schedule_draws_each_part_by_its_place(self):
        kinds = ["add_small", "add_100", "add_column", "copy_digits"]    # depths 0, 1, 2, 0
        s = self.make(schedule="ordered", options={"warmup": 1.0, "floor": 0.0}, records=120, kinds=kinds)
        s.mixed(self.corpus, 0)
        first = s.drawn["0.0"]
        self.assertEqual((first["add_100"], first["add_column"]), (0.0, 0.0))    # not in yet
        self.assertEqual(first["copy_digits"], 0.5)
        self.assertEqual(s.tally["0.0"][1].get("add_column", 0), 0)
        s.mixed(self.corpus, 1)
        self.assertGreater(s.drawn["1.0"]["add_100"], 0.0)                     # in by the second half

    def test_drawn_the_same_by_worker_processes(self):
        s = self.make()
        weights = s.schedule.weights()
        with mock.patch.dict(os.environ, {"NSM_SKILL_WORKERS": "2"}):
            here = s.batched("3.1", 40 * (CONTEXT - 1), weights, pool_records=10 ** 9)
            pooled = s.batched("3.1", 40 * (CONTEXT - 1), weights, pool_records=0)
        s._pool.shutdown()
        self.assertEqual([r.text for r in here], [r.text for r in pooled])
        self.assertGreaterEqual(sum(r.size for r in here), 40 * (CONTEXT - 1))

    def test_a_bad_config_is_refused(self):
        with self.assertRaises(ValueError):
            stream(tok=self.tok, share=0.1, records=100)
        with self.assertRaises(ValueError):
            stream(tok=self.tok, share=None)
        with self.assertRaises(ValueError):
            stream(tok=self.tok, share=0.1, profile="late")
        with self.assertRaises(ValueError):
            stream(tok=self.tok, share=0.1, schedule="ordered")
        with self.assertRaises(ValueError):
            stream(tok=self.tok, share=None, records=100).rows_for(40)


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


# the same, sized by records per skill: 10 epochs' worth, of which a smoke run reads a 50th of
# one (5 records a skill), as a final phase, the skills with prerequisites coming in later
TINY_RECORDS = TINY.replace('name = "qwen3-skills-tiny"', 'name = "qwen3-skills-tiny-records"').replace(
    "epochs = 1", "epochs = 10").replace("share = 0.2", 'records = 2500\nprofile = "late"\nphase_share = 0.8\n'
                                         'schedule = "ordered"\nwarmup = 0.5')


def smoke_run(test: unittest.TestCase, name: str, text: str):
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / f"{name}.toml"
        config.write_text(text, encoding="utf-8")
        env = {**os.environ, "PYTHONPATH": str(common.REPO), "PYTHONIOENCODING": "utf-8",
               "CUDA_VISIBLE_DEVICES": ""}
        done = subprocess.run([sys.executable, "-m", "training.train", str(config), "--smoke", "--force",
                               "--cpu"], cwd=common.REPO, env=env, capture_output=True, text=True,
                              encoding="utf-8")
        test.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-3000:])
    test.assertIn("skills: ", done.stdout)
    return done, max(SMOKE.glob(f"*_{name}_*"), key=lambda p: p.stat().st_mtime)


@unittest.skipUnless(os.environ.get("NSM_TRAIN_SMOKE"), "a whole run on the CPU: NSM_TRAIN_SMOKE=1")
class Smoke(unittest.TestCase):
    def test_a_run_sized_by_records(self):
        done, folder = smoke_run(self, "qwen3-skills-tiny-records", TINY_RECORDS)
        info = common.read_json(folder / "run.json")
        skills = info["dataset"]["skills"]
        self.assertEqual((skills["records"], skills["profile"], skills["schedule"]), (5, "late", "ordered"))
        self.assertEqual(skills["trained"]["rows"], skills["rows"])
        per_skill = sum(skills["trained"]["records"].values()) / len(skills["kinds"])
        self.assertAlmostEqual(per_skill, 5, delta=2.5)
        rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        evals = [r["skills"] for r in rows if r["kind"] == "eval"]
        self.assertEqual(evals[0]["rows"], 0)
        self.assertEqual([e["rows"] for e in evals], sorted(e["rows"] for e in evals))
        self.assertEqual(evals[-1]["rows"], skills["rows"])
        summary = common.read_json(folder / "eval" / f"d{info['dataset']['version']}" / "summary.json")
        self.assertIn("passed_records", summary["skills"])
        print(done.stdout[-1500:])

    def test_a_tiny_run_on_the_cpu(self):
        done, folder = smoke_run(self, "qwen3-skills-tiny", TINY)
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
