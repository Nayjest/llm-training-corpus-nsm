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


if __name__ == "__main__":
    unittest.main()
