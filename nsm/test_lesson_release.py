"""Replay decisions from natural-language capacity and timetable problems."""
from collections import Counter
from dataclasses import replace
import unittest

from nsm import lesson_release as lesson
from nsm.core import corpus
from nsm.core.realize import Language


class Lessons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(lesson.groups("en", 0))

    def test_six_languages_stay_aligned(self):
        expected = [(p, k) for p, k, _ in self.rows]
        self.assertEqual(len(expected), len(set(expected)))
        for code in Language.available():
            rows = list(lesson.groups(code, 0))
            self.assertEqual(expected, [(p, k) for p, k, _ in rows])
            self.assertEqual(Counter(p for p, _, g in rows for _ in g),
                             {"train": 256, "valid": 64, "probe": 64})
            self.assertEqual(len({i.text for _, _, g in rows for i in g}), 384)
            domains = {d for collection in lesson.DOMAINS.values() for d in collection}
            self.assertEqual(set(lesson.words(code)), domains)
            for _, _, group in rows:
                # Replay on serialized text alone, in a different order.
                lesson.validate_group(code, corpus.loads(corpus.dumps(group))[::-1])
                for direct, guided in zip(group[::2], group[1::2], strict=True):
                    self.assertEqual(direct.text.splitlines(), guided.text.splitlines()[:1]
                                     + guided.text.splitlines()[-2:])
                    self.assertNotIn("{", direct.text)

    def test_held_domains_and_values(self):
        owners = {}
        for seed in (0, 27):
            for part, _, group in lesson.groups("en", seed):
                for i in group:
                    key, change, _, _ = lesson.validate("en", i)
                    domain = key[0]
                    self.assertIn(domain, lesson.DOMAINS[part])
                    if domain in lesson.CAPACITY:
                        _, limit, count = key
                        self.assertEqual(part, owners.setdefault(("capacity", limit), part))
                        self.assertEqual(part, owners.setdefault(("box", limit, change, count), part))
                    else:
                        self.assertEqual(part, owners.setdefault(("schedule", *key[1:]), part))

    def test_only_one_number_changes_and_the_decision_flips(self):
        for _, _, items in self.rows:
            left, right = items[::2]
            story, q, reply = left.text.splitlines()
            other, same, changed = right.text.splitlines()
            self.assertEqual(q, same)
            self.assertNotEqual(reply, changed)
            self.assertEqual(len(story.split()), len(other.split()))
            words = [(a, b) for a, b in zip(story.split(), other.split(), strict=True) if a != b]
            self.assertEqual(len(words), 1)
            self.assertTrue(all(any(ch.isdigit() for ch in token) for token in words[0]))

    def test_exact_fit_and_overflow(self):
        saw_exact, saw_spare = False, False
        for _, _, items in self.rows:
            for i in items:
                key, used, _, result = lesson.validate("en", i)
                if key[0] in lesson.CAPACITY:
                    _, limit, request = key
                    saw_exact |= used + request == limit
                    saw_spare |= used + request < limit
                    self.assertEqual(result, "Yes." if used + request <= limit else "No.")
        self.assertTrue(saw_exact and saw_spare)

    def test_clock_intervals(self):
        crossed = False
        for _, _, items in self.rows:
            for i in items:
                key, shift, _, result = lesson.validate("en", i)
                if key[0] not in lesson.CAPACITY:
                    _, old, later, _ = key
                    h, m = map(int, result.rstrip(".").split(":"))
                    self.assertEqual(h*60 + m - (old + shift), later - old)
                    crossed |= h != later // 60
        self.assertTrue(crossed)

    def test_reject_corrupt_or_unrelated_questions(self):
        tour, weather = self.rows[0][2][1], self.rows[-1][2][1]
        for item, unrelated in ((tour, weather), (weather, tour)):
            lines = item.text.splitlines()
            for index in range(5):
                broken = lines.copy()
                broken[index] = unrelated.text.splitlines()[index]
                with self.assertRaises(ValueError):
                    lesson.validate("en", replace(item, text="\n".join(broken)))

    def test_reject_incomplete_or_mixed_groups(self):
        first, second = self.rows[0][2], self.rows[-1][2]
        for group in ([], first[:-1], first+[first[0]], first[1:]+[second[0]], first[1:]+[first[-1]]):
            with self.assertRaises(ValueError):
                lesson.validate_group("en", group)

    def test_seed_controls_content_and_order(self):
        self.assertEqual(self.rows, list(lesson.groups("en", 0)))
        self.assertNotEqual(self.rows, list(lesson.groups("en", 13)))
