"""Contract tests: answers are right, and every unit of a fine trace is
a record of a prerequisite skill written the same way (the dependency
edge is checked on the text, not assumed).

    python -m unittest experiments.skill_unlock.test_tasks
"""

from __future__ import annotations

import random
import re
import unittest

from experiments.skill_unlock import tasks as T


def value(s: str, order: str = "lsb") -> int:
    return int(s[::-1] if order == "lsb" else s)


class Tasks(unittest.TestCase):
    def test_drills_are_right(self):
        rng = random.Random(0)
        for _ in range(500):
            p, o = T.mul1(rng, 3, 3, "train")
            a, b = p[:-1].split("*")
            self.assertEqual(value(o), value(a) * int(b))
            p, o = T.add(rng, 3, 3, "train")
            x, y = p[:-1].split("+")
            self.assertEqual(value(o), value(x) + value(y))
            p, o = T.fact(rng, 3, 3, "train")
            self.assertEqual(value(o), eval(p[:-1]))

    def test_fine_trace_units_are_drill_records(self):
        rng = random.Random(1)
        for n, m in ((2, 2), (3, 3), (4, 4), (5, 3)):
            for _ in range(200):
                p, o = T.trace(rng, n, m, "train")
                A, B = p[:-1].split("*")
                body, answer = o.split("#")
                units = [u for u in body.split(";") if u]
                self.assertEqual(len(units), 2 * m - 1)
                for j, u in enumerate(units[:m]):        # mul1 records: A * (j-th digit of B)
                    self.assertTrue(re.fullmatch(rf"\d{{{n}}}\*\d=\d{{{n + 1}}}", u), u)
                    left, prod = u.split("=")
                    a, d = left.split("*")
                    self.assertEqual(a, A)
                    self.assertEqual(d, B[j])
                    self.assertEqual(value(prod), value(a) * int(d))
                for u in units[m:]:                      # add records of width n+m
                    self.assertTrue(re.fullmatch(rf"\d{{{n + m}}}\+\d{{{n + m}}}=\d{{{n + m}}}", u), u)
                    left, s = u.split("=")
                    x, y = left.split("+")
                    self.assertEqual(value(s), value(x) + value(y))
                self.assertEqual(value(answer), value(A) * value(B))

    def test_orders_and_styles_agree(self):
        for order in ("lsb", "msb"):
            for style in ("fine", "coarse"):
                for k in range(100):
                    p, o = T.target(random.Random(k), 3, 3, "train", order=order, style=style)
                    A, B = p[:-1].split("*")
                    self.assertEqual(value(o.split("#")[1], order), value(A, order) * value(B, order))

    def test_internalisation_ends_in_direct(self):
        p0, o0 = T.target(random.Random(5), 3, 3, "train", drop=5)
        p1, o1 = T.direct(random.Random(5), 3, 3, "train")
        self.assertEqual((p0, o0), (p1, o1))
        self.assertTrue(o1.startswith("#"))

    def test_splits_do_not_overlap(self):
        train = {T.draw_pair(random.Random(i), 3, 3, "train") for i in range(3000)}
        test = {T.draw_pair(random.Random(i), 3, 3, "test") for i in range(3000)}
        self.assertFalse(train & test)

    def test_a_test_pair_and_its_mirror_are_both_test(self):
        # Otherwise b*a, trained, would answer the test pair a*b by symmetry
        train = {T.draw_pair(random.Random(i), 2, 2, "train") for i in range(20000)}
        test = {T.draw_pair(random.Random(i), 2, 2, "test") for i in range(2000)}
        self.assertFalse({(b, a) for a, b in test} & train)
        sums = {T.add(random.Random(i), 1, 1, "train")[0] for i in range(20000)}
        for i in range(500):
            p, _ = T.add(random.Random(i), 1, 1, "test")
            x, y = p[:-1].split("+")
            self.assertNotIn(f"{y}+{x}=", sums)

    def test_boundary_records_fit_the_context(self):
        # run.py's default context is 256 tokens: BOS + prompt + output + EOS
        for size in (2, 3, 4, 5):
            p, o = T.trace(random.Random(0), size, size, "train")
            self.assertLessEqual(len(p) + len(o) + 2, 256, size)

    def test_boundary_shards_cover_the_grid_once(self):
        from experiments.skill_unlock import boundary as B
        cells = B.grid(B.MODELS, B.SIZES, B.ROUTES, B.SEEDS)
        keys = [c["key"] for c in cells]
        self.assertEqual(len(keys), len(set(keys)))
        got = [c["key"] for k in range(6) for c in B.shard(cells, 6, k, B.BUDGET)]
        self.assertEqual(sorted(got), sorted(keys))


if __name__ == "__main__":
    unittest.main()
