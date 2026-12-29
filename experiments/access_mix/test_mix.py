"""Fast checks on a small, deliberately ambiguous inventory."""

from unittest import TestCase

from .mix import Item, rotation, token_budget


def row(n, answer="yes"):
    return Item(str(n), answer, "verify", "world", ("f",))


class RotationTests(TestCase):
    def setUp(self):
        self.base = [row(i) for i in range(10)]
        self.more = [row(i) for i in range(10, 22)]
        self.answers = [row(3, f"other{i}") for i in range(5)]
        self.pool = self.base + self.more + self.answers

    def test_expansion(self):
        plan = rotation(self.base, self.pool, 0, epochs=4)
        self.assertEqual(plan, rotation(self.base, self.pool, 0, epochs=4))
        self.assertNotEqual(plan, rotation(self.base, self.pool, 1, epochs=4))
        seen = {r for epoch in plan for r in epoch}
        self.assertTrue(set(self.base + self.more) <= seen <= set(self.pool))
        self.assertEqual(len(seen.intersection(self.answers)), 3)
        for epoch in plan:
            self.assertEqual(len(epoch), len(self.base))
            self.assertEqual(len(epoch), len({r.prompt for r in epoch}))

    def test_full_keeps_all_answers(self):
        plan = rotation(self.base, self.pool, 2, one_answer=False, epochs=3)
        self.assertEqual({r for epoch in plan for r in epoch}, set(self.pool))

    def test_token_budget_and_prompt_protection(self):
        plan = rotation(self.base, self.pool, 0, epochs=4)
        sizes = {r.key: (10 if r in self.base else 11) for r in self.pool}
        held = {"2", "3", "21"}
        guarded = list(token_budget(self.base, plan, held, sizes))
        self.assertEqual(
            {r for epoch in guarded for r in epoch},
            {r for epoch in plan for r in epoch if r.prompt not in held},
        )
        self.assertEqual(len(guarded), len(plan))
        for epoch in guarded:
            self.assertLessEqual(sum(sizes[r.key] for r in epoch), 100)
            self.assertEqual(len(epoch), len({r.prompt for r in epoch}))
        with self.assertRaises(ValueError):
            list(
                token_budget(
                    self.base, plan, held, {r.key: 1000 if r in self.more else 10 for r in self.pool}
                )
            )

    def test_undersized_and_ambiguous_baselines(self):
        with self.assertRaises(ValueError):
            rotation(self.base, self.pool, 0, epochs=2)
        with self.assertRaises(ValueError):
            rotation([row(0), row(0, "no")], self.pool, 0)
