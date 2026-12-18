"""Checks of the catalogue records: answers recomputed from the text,
the split, the least-significant-first notation, and the grid.

    python -m unittest experiments.catalogue.test_run
"""

from __future__ import annotations

import random
import unittest

from experiments.catalogue import cases as P
from experiments.catalogue import run as C


class Records(unittest.TestCase):
    def test_answers_follow_from_the_text(self):
        """The pilot's validator recomputes every answer from the record's
        own text, in the canonical and the surface arm, on both splits."""
        rng = random.Random(5)
        for skill in C.SKILLS:
            for arm in ("canonical", "surface"):
                for split in ("train", "test"):
                    for _ in range(6):
                        rec, prompt, output = C.make(skill, arm, rng, split)
                        self.assertTrue(P.verify(rec), f"{skill} {arm}: {prompt!r} -> {output!r}")
                        if arm == "canonical":
                            self.assertTrue(prompt.endswith("\n< "))
                            self.assertEqual(output, rec.answer)

    def test_split_keeps_test_problems_and_their_mirrors_out(self):
        rng = random.Random(6)
        for skill in C.SKILLS:
            if C.is_fact(skill):
                continue
            for _ in range(40):
                payload, _, _ = C.problem(skill, rng, "train")
                self.assertFalse(C.is_test(payload), skill)
                payload, _, _ = C.problem(skill, rng, "test")
                self.assertTrue(C.is_test(payload), skill)
        self.assertEqual(C.canonical_key({"expr": "72+2"}), C.canonical_key({"expr": "2+72"}))
        self.assertEqual(C.canonical_key({"expr": "26 ? 12"}), C.canonical_key({"expr": "12 ? 26"}))
        self.assertEqual(C.canonical_key({"expr": "gcd(12,80)"}), C.canonical_key({"expr": "gcd(80,12)"}))
        self.assertNotEqual(C.canonical_key({"expr": "37-29"}), C.canonical_key({"expr": "29-37"}))

    def test_facts_are_the_small_tables(self):
        for skill in ("mul_table", "count_up", "primes_list", "bytes_of_char"):
            self.assertTrue(C.is_fact(skill), skill)
        for skill in ("mul_large", "copy_digits", "sort_seq", "add_column"):
            self.assertFalse(C.is_fact(skill), skill)

    def test_lsb_reverses_numbers_only(self):
        self.assertEqual(C.lsb("Write value=217 in hexadecimal.\n< D9"),
                         "Write value=712 in hexadecimal.\n< 9D")
        self.assertEqual(C.lsb("A list: 8 u 7 z, UTF-8 of 1F4"), "A list: 8 u 7 z, UTF-8 of 4F1")
        self.assertEqual(C.lsb("21//3=7 r0"), "12//3=7 r0")

    def test_the_fixed_surface_says_when_to_think(self):
        """In the pilot's surface a thinking answer and a whole trace follow
        the same system line (F12); in `surface_fixed` the line tells them apart."""
        rng = random.Random(9)
        for arm, decidable in (("surface", False), ("surface_fixed", True)):
            shapes: dict[str, set[bool]] = {}
            for _ in range(600):
                rec, prompt, output = C.make("add_column", arm, rng, "train")
                if rec.header in ("chat", "chat_think"):
                    system = prompt.split("<|im_end|>", 1)[0]
                    shapes.setdefault(system, set()).add(output.startswith("<think>"))
            self.assertEqual(all(len(v) == 1 for v in shapes.values()), decidable, arm)
        _, prompt, output = C.make("is_prime", "surface_fixed", random.Random(1), "train")
        self.assertNotIn("<think>", prompt + output)   # no trace, no thinking, the old line

    def test_traces_end_in_the_answer_and_every_line_holds(self):
        from experiments.catalogue.traces import TRACES, check
        for skill in TRACES:
            rng = random.Random(11)
            for scale in (None, "extrapolate"):
                for _ in range(150):
                    seed = rng.random()
                    _, _, plain = C.make(skill, "canonical", random.Random(seed), "train", scale)
                    _, _, trace = C.make(skill, "trace", random.Random(seed), "train", scale)
                    self.assertEqual(check(trace), [], skill)
                    last = trace.split(" ; ")[-1]
                    self.assertTrue(last.endswith(plain.split(" ; ")[-1].split("=")[-1].strip()) or
                                    last.endswith(plain), (skill, trace, plain))
        self.assertEqual(check("23//6=3 r5 ; 3*2+1=7 ; 87+4=91"), [])
        self.assertEqual(check("23//6=3 r4 ; 3*2+1=8 ; 87+4=90"), ["23//6=3 r4", "3*2+1=8", "87+4=90"])

    def test_records_fit_the_context(self):
        rng = random.Random(8)
        for skill in C.SKILLS:
            for arm in C.ARMS:
                for scale in (None, "extrapolate"):
                    prompt, output = C.texts(skill, arm, rng, "test", scale)
                    self.assertLess(len((prompt + output).encode("utf-8")) + 2, 1024, skill)


class Grid(unittest.TestCase):
    def test_every_run_in_exactly_one_shard(self):
        cells = C.grid()
        self.assertEqual(len(cells), 81 * 3 * 3)
        keys = [c["key"] for i in range(10) for c in C.shard(cells, 10, i)]
        self.assertEqual(sorted(keys), sorted(c["key"] for c in cells))


class Schedules(unittest.TestCase):
    def test_shares(self):
        from experiments.catalogue import mix as M
        roots = {s for s in C.SKILLS if not P.CASES[s][2]}
        for schedule in M.SCHEDULES:
            for mastered in (set(), {"copy_digits"}, set(C.SKILLS)):
                w = M.weights(schedule, mastered, roots | mastered, {})
                self.assertAlmostEqual(sum(w.values()), 1.0)
        w = M.weights("graph", set(), roots, {})
        self.assertEqual(set(w), roots)
        w = M.weights("gated", {"copy_digits"}, roots, {})
        self.assertAlmostEqual(w["copy_digits"], M.REPLAY)
        hist = {s: [0.0, 0.0, 0.0] for s in C.SKILLS}
        hist["add_100"] = [0.1, 0.3, 0.6]
        w = M.weights("progress", set(), set(), hist)
        self.assertGreater(w["add_100"], 0.9)
        self.assertGreater(min(w.values()), 0.0)
        half = set(C.SKILLS[:40])
        for replay in ("0.5", "auto"):
            w = M.weights("gated", half, set(C.SKILLS), {}, replay)
            self.assertAlmostEqual(sum(w.values()), 1.0)
        w = M.weights("gated", half, set(C.SKILLS), {}, "auto")
        self.assertAlmostEqual(w["copy_digits"], 1 / len(C.SKILLS))   # a mastered skill keeps its uniform share
        self.assertAlmostEqual(sum(w[s] for s in half), 0.5, places=1)

    def test_prerequisites_form_a_graph_without_cycles(self):
        seen: dict[str, int] = {}

        def depth(s, path=()):
            self.assertNotIn(s, path)
            if s not in seen:
                seen[s] = 1 + max((depth(p, path + (s,)) for p in P.CASES[s][2]), default=0)
            return seen[s]

        for s in C.SKILLS:
            depth(s)


if __name__ == "__main__":
    unittest.main()
