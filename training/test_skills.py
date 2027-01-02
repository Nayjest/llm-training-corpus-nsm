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
    return tokenizer.load(tokenizer.ensure(8192, common.stats()["version"]))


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
        words = data.Symbolic().siblings
        self.assertEqual(self.s.kinds, tuple(k for k in symbolic.KINDS if k not in words))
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
        # Replay the draw independently. Each row must contain the longest
        # whole prefix that fits, in order, then only padding.
        records = self.s.records(random.Random(f"skills:{self.s.seed}:0"), 10 * (CONTEXT - 1),
                                 self.s.drawn["0"])
        random.Random(f"{self.s.seed}:0").shuffle(records)
        pending = iter(r for r in records if r.size < CONTEXT)
        rec = next(pending)
        for row in skill.tolist():
            expected = [self.s.eos]
            while rec is not None and len(expected) + rec.size <= CONTEXT:
                expected.extend([*rec.ids, self.s.eos])
                rec = next(pending, None)
            self.assertGreater(len(expected), 1)
            self.assertEqual(row, expected + [-1] * (CONTEXT - len(expected)))

    def test_packing_density_over_a_larger_sample(self):
        # Records fill a row one after another until the next one does not fit. Skill records
        # of about 51 tokens (every digit a token since #414) fill 0.766 of 400 rows of 128
        # tokens (sd 0.006 over 30 epochs), 0.93 at 512; one record a row would fill 0.40.
        # Fewer rows vary too much for a bound near that: of 100 epochs, 11 of 128 rows and
        # 38 of 10 rows filled 0.75 or less.
        skill = self.s.rows(400, 0)
        self.assertGreater(float((skill >= 0).float().mean()), 0.72)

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


class Gate(unittest.TestCase):
    def test_mastered_after_two_checks_at_97(self):
        g = data.Gated(("a", "b", "c", "d"), options={"gate": 0.97, "gate_checks": 2, "kept": 0.2})
        self.assertEqual(set(g.weights().values()), {0.25})
        g.update(250, {"a": 0.98, "b": 0.99, "c": 0.5, "d": 0.1})
        self.assertEqual(g.mastered, {})                                  # one check is not enough
        g.update(500, {"a": 0.97, "b": 0.95, "c": 0.5, "d": 0.1})
        self.assertEqual(g.mastered, {"a": 500})                          # b's streak broke
        w = g.weights()
        self.assertAlmostEqual(w["a"], 0.2)
        self.assertAlmostEqual(w["b"], 0.8 / 3)
        g.update(750, {"a": 0.5, "b": 0.98, "c": 0.5, "d": 0.1})
        self.assertIn("a", g.mastered)                                    # once mastered, it stays
        again = data.Gated(("a", "b", "c", "d"), state=g.state())
        self.assertEqual((again.mastered, again.streak), (g.mastered, g.streak))
        with self.assertRaises(ValueError):
            data.Gated(("a",), options={"kept": 1.5})

    def test_all_mastered_is_uniform(self):
        g = data.Gated(("a", "b"), options={"gate_checks": 1})
        g.update(250, {"a": 1.0, "b": 1.0})
        self.assertEqual(g.weights(), {"a": 0.5, "b": 0.5})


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

    def test_a_gated_stream_draws_each_part_when_it_is_reached(self):
        eager = self.make(records=120)
        lazy = self.make(records=120, schedule="gated", options={"gate_checks": 1})
        self.assertTrue(lazy.lazy and not eager.lazy)
        out, at = lazy.mixed(self.corpus, 0)
        self.assertTrue((out[at] == -1).all())                            # nothing drawn yet
        first = lazy.due(0, int(torch.nonzero(at)[0]) + 1)
        self.assertEqual(len(first), 1)                                   # the first part only
        for places, rows in first + lazy.due(0, len(at)):
            out[places] = rows
        same, _ = eager.mixed(self.corpus, 0)
        self.assertTrue(torch.equal(out, same))                           # no gate passed: uniform's rows
        out1, at1 = lazy.mixed(self.corpus, 1)
        lazy.seen(250, {"add_column": 1.0, "copy_digits": 0.1, "div_steps": 0.1, "count_up": 0.1})
        lazy.due(0, len(at))
        lazy.due(1, len(at1))
        self.assertAlmostEqual(lazy.drawn["1.0"]["add_column"], 0.2)      # mastered: in the kept 20%
        self.assertEqual(lazy.trained(1, int(at1.sum()))["rows"], lazy.plan.skills)
        with self.assertRaises(ValueError):
            stream(tok=self.tok, share=0.1, schedule="gated")

    def test_drawn_the_same_by_worker_processes(self):
        s = self.make()
        weights = s.schedule.weights()
        # Clearing os.environ on Windows loses empty Git variables used by later cloud tests.
        key = "NSM_SKILL_WORKERS"
        if key in os.environ:
            self.addCleanup(os.environ.__setitem__, key, os.environ[key])
        else:
            self.addCleanup(os.environ.pop, key, None)
        os.environ[key] = "2"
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


class Words:
    """A source of skills with a kind in words beside its kind in digits."""

    name = "test-words"
    replaces = "symbolic"
    kinds = ("add", "add_words", "copy")
    facts = frozenset()
    siblings = {"add_words": "add"}
    needs = {}
    WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

    def draw(self, kind, rng, lang, split):
        a, b = rng.randrange(5), rng.randrange(5)
        if kind == "add":
            return f"> Compute: {a}+{b}.\n< {a + b}.", f"{min(a, b)}+{max(a, b)}"
        if kind == "add_words":
            return f"> How much is {self.WORDS[a]} plus {self.WORDS[b]}?\n< {self.WORDS[a + b].capitalize()}.", \
                f"{min(a, b)}+{max(a, b)}"
        return f"> Repeat exactly: {a} {b}.\n< {a} {b}.", f"{a} {b}"


class Notation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tok()
        data.GENERATORS["test-words"] = Words

    @classmethod
    def tearDownClass(cls):
        del data.GENERATORS["test-words"]

    def make(self, **kw):
        return stream(tok=self.tok, share=None, records=kw.pop("records", 40), generators="test-words", **kw)

    def test_digits_alone_by_default(self):
        s = self.make()
        self.assertEqual((s.kinds, s.skills), (("add", "copy"), 2))

    def test_both_notations_share_a_skills_records(self):
        s = self.make(notation="both", records=600)
        self.assertEqual(s.kinds, ("add", "add_words", "copy"))
        self.assertEqual((s.units, s.skills), ({"add": 0.5, "add_words": 0.5, "copy": 1.0}, 2.0))
        self.assertEqual(s.by_units(s.schedule.weights()), {"add": 0.25, "add_words": 0.25, "copy": 0.5})
        s.plan_run([40, 40])
        self.assertEqual(s.plan.skills, round(600 * 2 / s.per_row))    # two skills, as in digits
        for e in (0, 1):
            s.mixed(torch.zeros((40, CONTEXT), dtype=torch.int32), e)
        done = s.trained(1, s.plan.skill_rows(1))["records"]
        self.assertAlmostEqual(done["add"] / done["copy"], 0.5, delta=0.2)
        self.assertAlmostEqual(done["add_words"] / done["copy"], 0.5, delta=0.2)

    def test_both_needs_kinds_in_words(self):
        if data.Symbolic().siblings:
            self.skipTest("nsm.core.symbolic has kinds in words")
        with self.assertRaises(ValueError):
            stream(tok=self.tok, share=None, records=40, notation="both")
        with self.assertRaises(ValueError):
            stream(tok=self.tok, share=None, records=40, notation="roman")
        with self.assertRaises(ValueError):
            stream(tok=self.tok, share=0.1, scramble=True)


class Scramble(unittest.TestCase):
    def test_another_records_answers_in_the_same_shape(self):
        text = "> Compute: 3+4.\n< 7.\n> And then?\n< 9."
        donor = "> Compute: 1+1.\n< 2.\n> And then?\n< 5."
        self.assertEqual(data.scrambled(text, donor), "> Compute: 3+4.\n< 2.\n> And then?\n< 5.")
        self.assertEqual(data.shape(text), (True, True))
        self.assertNotEqual(data.shape("> Say it.\n< Seven."), data.shape("> Compute: 3+4.\n< 7."))

    def test_numbers_made_wrong_in_their_own_notation(self):
        self.assertEqual(data.wrong_numbers("< 62+29=91.", "en"), "< 80+06=63.")
        line = data.wrong_numbers("< Двадцять дев'ять.", "uk")
        self.assertNotEqual(line, "< Двадцять дев'ять.")
        self.assertTrue(line.startswith("< Д") and line.endswith("."))
        self.assertEqual(len(data.WORD.findall(line)), 2)                # a word for a word
        self.assertEqual(data.wrong_numbers("< Ann.", "en"), "< Ann.")
        self.assertEqual(data.scrambled("> 1+2?\n< 3.", "> 4+4?\n< 8.", "en"), "> 1+2?\n< 4.")

    def test_scrambled_answers_do_not_follow(self):
        kinds = ["copy_digits", "add_small", "mul_table"]
        for seed in ("a", "b"):
            plain = data._texts(("symbolic", kinds, [1, 1, 1], ["en", "uk"], seed, "train", 120, False))
            mixed = data._texts(("symbolic", kinds, [1, 1, 1], ["en", "uk"], seed, "train", 120, True))
            self.assertEqual([k for k, _, _ in plain][:5], [k for k, _, _ in mixed][:5])
            copies = [t for k, _, t in mixed if k == "copy_digits"]
            kept = [t for t in copies if t.split("\n< ")[1].rstrip(".") in t.split("\n")[0]]
            self.assertLess(len(kept), 0.2 * len(copies))           # a copy no longer copies
            for _, _, t in mixed:
                self.assertEqual(len(data.answer_lines(t)), t.count("\n< "))


class Numbers(unittest.TestCase):
    def test_records_by_the_numbers_they_hold(self):
        t = tok()
        texts = [("Ann had 3 cats.\n> How many cats?\n< 3.", "story"),
                 ("Ann had three cats.\n> How many cats?\n< Three.\n> Who had them?\n< Ann.", "story"),
                 ("Ann had a cat.\n> Who had it?\n< Ann.", "story"),
                 ("> Compute: 2+2.\n< 4.", "symbolic")]
        recs = []
        for i, (text, kind) in enumerate(texts):
            enc = t.encode(text, add_special_tokens=False)
            recs.append(data.answered(data.Record("en", "valid", i, text, enc.ids, [s for s, _ in enc.offsets], kind)))
        scored = [(np.ones(r.size), np.ones(r.size, dtype=bool), None) for r in recs]
        scored[1][1][recs[1].answers[0][0]] = False                  # «Three.» is wrong
        found = evaluate.number_sums({("en", "valid"): recs}, {("en", "valid"): scored})
        self.assertEqual(found["valid/digits"][4:], [1, 1])
        self.assertEqual(found["valid/words"][4:], [2, 1])
        self.assertEqual(found["valid/none"][4:], [1, 1])
        self.assertEqual(found["valid/number answers"][4:], [2, 1])   # «3.» and «Three.»; the sum is symbolic
        self.assertIn("дев'ять", evaluate.number_words("uk"))
        self.assertNotIn("y", evaluate.number_words("es"))


class FencedAnswers(unittest.TestCase):
    """An answer of several lines is a fenced block (`nsm.chat.answer_spans`):
    its span covers the block, the plain layout leaves it out, and the
    answer rows show it whole."""
    TEXT = ("File people.csv:\nname,age\nKate,34\n> Write it as JSON.\n< ```json\n"
            '[{"name": "Kate", "age": 34}]\n```\n> How old is Kate?\n< 34.')
    BLOCK = '```json\n[{"name": "Kate", "age": 34}]\n```'

    def record(self, t):
        enc = t.encode(self.TEXT, add_special_tokens=False)
        return data.answered(data.Record("en", "valid", 0, self.TEXT, enc.ids, [s for s, _ in enc.offsets], "x"))

    def test_the_span_covers_the_block(self):
        t = tok()
        r = self.record(t)
        self.assertEqual([line for _, _, line in r.answers], [4, 8])
        first, last, _ = r.answers[0]
        self.assertEqual(t.decode(r.ids[first:last]).strip(), self.BLOCK)
        start, end, _ = data.answer_blocks(self.TEXT)[0]
        self.assertEqual((start, end), (self.TEXT.index("< ```"), self.TEXT.index("```\n>") + 3))
        self.assertLessEqual(r.starts[last - 1], end)        # through the fence's line break
        self.assertGreater(r.starts[last], end)
        self.assertEqual(r.answers[1][1], len(r.ids) + 1)
        text, answer = data.char_counts(r)
        self.assertEqual(answer, len(self.BLOCK) + 2 + len(" 34.") + 1)
        self.assertEqual(text + answer, len(self.TEXT) + 1)

    def test_plain_keeps_the_input_alone(self):
        self.assertEqual(data.plain_of(self.TEXT), "File people.csv:\nname,age\nKate,34")

    def test_answer_rows_show_the_block(self):
        t = tok()
        r = self.record(t)
        eos = data.eos_id(t)
        guess = np.array(r.ids + [eos])                  # every token right
        rows = evaluate.answer_rows(t, {("en", "valid"): [r]},
                                    {("en", "valid"): [(np.ones(r.size), np.ones(r.size, dtype=bool), guess)]}, eos)
        self.assertEqual([(row["gold"], row["predicted"]) for row in rows],
                         [(self.BLOCK, self.BLOCK), ("34.", "34.")])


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


class Limits(unittest.TestCase):
    """`limits`: the kinds whose answer one pass does not compute leave the
    stream with their kinds in words; the kinds that write their steps stay."""

    def test_the_answers_beyond_one_pass_leave_and_their_steps_stay(self):
        gens = data.Symbolic()
        self.assertEqual(gens.beyond, {"mul_large": "mul_large_scratch", "binary_enc": "binary_trace",
                                       "div_mod": "div_steps", "div_mod_words": "div_steps"})
        full = stream(notation="both")
        s = stream(notation="both", limits=True)
        self.assertEqual(set(full.kinds) - set(s.kinds), set(gens.beyond))
        self.assertLessEqual(set(gens.beyond.values()), set(s.kinds))
        self.assertEqual(s.left_out, gens.beyond)
        self.assertEqual(full.left_out, {})
        self.assertEqual(s.skills, full.skills - 3)       # div_mod and div_mod_words were one skill
        self.assertFalse(set(gens.beyond) & set(s.tests(2)))

    def test_named_kinds_keep_to_the_limits_too(self):
        self.assertEqual(stream(limits=True, kinds=["mul_large", "count_up"]).kinds, ("count_up",))
        self.assertEqual(stream(kinds=["mul_large", "count_up"]).kinds, ("mul_large", "count_up"))


class ProbeFacts(unittest.TestCase):
    """The skill stream never trains a fact the probe holds out: 3 + 4, 2 + 6
    and 6 × 7, in any form, a step's line included, in digits or in words."""

    def test_10000_train_draws_hold_no_probe_fact(self):
        import dataclasses
        from nsm.core import symbolic
        from nsm.core.realize import Language
        gens = data.Symbolic()
        rng = random.Random(0)
        kinds = list(gens.kinds)
        found = []
        for i in range(10_000):
            kind = kinds[i % len(kinds)]
            lang = ("en", "es", "pl", "uk")[i % 4]
            text, _ = gens.draw(kind, rng, lang, "train")
            if data.PROBE_FACTS.search(text.replace(" ", "")):
                found.append((kind, text))
            sibling = gens.siblings.get(kind)
            if sibling:                  # the problem said in words: its digits as the sibling writes them
                q = text.split("\n")[0][2:]
                r = symbolic.read_question(kind, q, Language.load(lang))
                if r is not None:
                    digits = symbolic.render(Language.load("en"), dataclasses.replace(r, kind=sibling))
                    if data.PROBE_FACTS.search(digits.replace(" ", "")):
                        found.append((kind, text))
        self.assertEqual(found, [])

    def test_the_facts_are_found_in_every_form(self):
        for text in ("> Only the result: 3+4.\n< 7.", "< 4+3=7 ; 7-5=2", "< 8-6=2", "< 7-3=4", "6*7=42",
                     "< 42//6=7", "> 2 + 6 =?"):
            self.assertTrue(data.PROBE_FACTS.search(text.replace(" ", "")), text)
        for text in ("14+3=17", "3+45", "24+13", "6*70", "1.3+4", "3+4.5", "17-4=13", "42//60"):
            self.assertFalse(data.PROBE_FACTS.search(text.replace(" ", "")), text)

    def test_a_test_draw_is_not_filtered(self):
        # the held-out records that score the skills stay as every run before drew them
        from nsm.core import symbolic
        gens = data.Symbolic()
        for seed in range(200):
            a = gens.draw("add_small", random.Random(seed), "en", "test")
            b = symbolic.draw("add_small", random.Random(seed), "en", "test")
            self.assertEqual(a, (b.text, b.key))


class ChatRows(unittest.TestCase):
    """The chat phase's skill rows: fresh records in the chat layout, the
    loss mask on their assistant turns alone."""

    def test_rows_are_chat_turns_with_the_answers_masked_in(self):
        t = tok()
        s = stream(tok=t, kinds=["add_column", "count_up", "ring_multiturn"], context=256)
        rows, masks, counts = s.chat_rows(6)
        self.assertEqual(tuple(rows.shape), (6, 256))
        self.assertEqual(rows.shape, masks.shape)
        user, assistant, end = (t.token_to_id(x) for x in ("<|user|>", "<|assistant|>", "<|end|>"))
        self.assertTrue(bool((rows == user).any()) and bool((rows == assistant).any()))
        self.assertGreater(sum(counts.values()), 6)
        self.assertLessEqual(set(counts), {"add_column", "count_up", "ring_multiturn"})
        masked = rows[masks == 1]
        self.assertFalse(bool((masked == user).any()) or bool((masked == assistant).any()))
        self.assertTrue(bool((masked == end).any()))       # each turn's <|end|> is learnt
        self.assertTrue(bool((masks == 0).any() & (rows >= 0).any()))
        again, _, _ = stream(tok=t, kinds=["add_column", "count_up", "ring_multiturn"], context=256).chat_rows(6)
        self.assertTrue(torch.equal(rows, again))


TINY = """name = "skills-tiny"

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
eval_numbers = true

[skills]
share = 0.2
"""


# the same, sized by records per skill: 10 epochs' worth, of which a smoke run reads a 50th of
# one (5 records a skill), as a final phase, under the strict gate (its skill rows drawn as
# training reaches them), their answers scrambled
TINY_RECORDS = TINY.replace('name = "skills-tiny"', 'name = "skills-tiny-records"').replace(
    "epochs = 1", "epochs = 10").replace("share = 0.2", 'records = 2500\nprofile = "late"\nphase_share = 0.8\n'
                                         'schedule = "gated"\nscramble = true')


# the chat model's recipe in small: the layouts, the gate, both notations, the limits, and a
# chat phase that reads skill rows too
TINY_CHAT = TINY.replace('arch = "qwen3"', 'arch = "value_gated"').replace("layers = 1", "layers = 2").replace(
    'name = "skills-tiny"', 'name = "skills-tiny-chat"').replace(
    "epochs = 1", "epochs = 10").replace(
    'vocab = 8192', 'vocab = 8192\nlayouts = { chat = 0.4, corpus = 0.4, plain = 0.2 }').replace(
    "share = 0.2", 'records = 2500\nschedule = "gated"\nnotation = "both"\nlimits = true\n\n'
                   '[chat]\nenabled = true\nshare = 0.2')


def smoke_run(test: unittest.TestCase, name: str, text: str):
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / f"{name}.toml"
        config.write_text(text, encoding="utf-8")
        env = {**os.environ, "PYTHONPATH": str(common.REPO), "PYTHONIOENCODING": "utf-8",
               "CUDA_VISIBLE_DEVICES": ""}
        done = subprocess.run([sys.executable, "-m", "training.train", str(config), "--smoke", "--force",
                               "--cpu", "--no-books"], cwd=common.REPO, env=env, capture_output=True, text=True,
                              encoding="utf-8")
        test.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-3000:])
    test.assertIn("skills: ", done.stdout)
    folder = max(SMOKE.glob(f"*_{name}-inplace0.5-*"), key=lambda p: p.stat().st_mtime)
    inserted = common.read_json(folder / "run.json")["dataset"]["chat_instructions"]
    test.assertGreater(inserted["records"], 0)
    test.assertEqual(inserted["phase"], "chat" if "[chat]" in text else "main")
    return done, folder


@unittest.skipUnless(os.environ.get("NSM_TRAIN_SMOKE"), "a whole run on the CPU: NSM_TRAIN_SMOKE=1")
class Smoke(unittest.TestCase):
    def test_a_run_sized_by_records(self):
        done, folder = smoke_run(self, "skills-tiny-records", TINY_RECORDS)
        info = common.read_json(folder / "run.json")
        skills = info["dataset"]["skills"]
        self.assertEqual((skills["records"], skills["profile"], skills["schedule"], skills["scramble"]),
                         (5, "late", "gated", True))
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
        self.assertLessEqual({"valid/digits", "valid/words", "valid/none", "valid/number answers"},
                             set(summary["numbers"]))
        self.assertTrue(all("numbers" in r for r in rows if r["kind"] == "eval"))
        print(done.stdout[-1500:])

    def test_a_chat_run_keeps_the_skills_in_its_chat_phase(self):
        done, folder = smoke_run(self, "skills-tiny-chat", TINY_CHAT)
        info = common.read_json(folder / "run.json")
        skills = info["dataset"]["skills"]
        self.assertEqual(info["config"]["model"]["arch"], "value_gated")
        self.assertEqual(set(skills["left_out"]), {"mul_large", "binary_enc", "div_mod", "div_mod_words"})
        self.assertFalse(set(skills["left_out"]) & set(skills["kinds"]))
        phase = skills["chat_phase"]
        self.assertGreater(info["chat_steps"], 0)
        self.assertGreater(phase["rows"], 0)
        self.assertAlmostEqual(phase["share"], skills["share"], delta=0.05)
        self.assertLessEqual(set(phase["records"]), set(skills["kinds"]))
        self.assertEqual(info["result"]["skills_chat"]["total"], len(skills["kinds"]))
        summary = common.read_json(folder / "eval" / f"d{info['dataset']['version']}" / "summary.json")
        self.assertEqual(set(summary["skills_chat"]["accuracy"]), set(skills["kinds"]))
        self.assertIn("skill rows", done.stdout)
        self.assertTrue(info["tokenizer"]["name"].endswith("-digits"))
        print(done.stdout[-1500:])

    def test_a_tiny_run_on_the_cpu(self):
        done, folder = smoke_run(self, "skills-tiny", TINY)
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
