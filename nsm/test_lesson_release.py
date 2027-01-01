"""Cross-domain policies are recoverable from a plain serialized lesson."""
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
import unittest

from nsm import lesson_release as lesson
from nsm.core import corpus


class Lessons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(lesson.groups("en", 0))

    def test_six_languages_stay_aligned(self):
        expected = [(p, k, len(items)) for p, k, items in self.rows]
        self.assertEqual(len(expected), len({key for _, key, _ in expected}))
        for code in lesson.CODES:
            rows = list(lesson.groups(code, 0))
            self.assertEqual(expected, [(p, k, len(items)) for p, k, items in rows])
            counts = Counter(p for p, _, group in rows for _ in group)
            self.assertEqual(counts, {"train": 2048, "valid": 384, "probe": 384})
            self.assertEqual(len({i.text for _, _, group in rows for i in group}), 2816)
            self.assertEqual(len({i.draw for _, _, group in rows for i in group}), 2816)
            for _, _, group in rows:
                for i in group:
                    self.assertTrue(i.closed and i.type == "lesson" and not i.word)
                    self.assertFalse(any(c in i.text for c in ("{", "}", "\n\n")))
                # Headers and flags in the manifest must not be needed to read the text.
                for raw, item in zip((group[0], group[-1]), corpus.loads(corpus.dumps([group[0], group[-1]])),
                                     strict=True):
                    self.assertEqual(raw.text, item.text)
                    self.assertFalse(item.tags or item.draw)
                    self.assertEqual(lesson.validate(code, raw), lesson.validate(code, item))

    def test_held_domains_and_values(self):
        owners = defaultdict(set)
        roles = defaultdict(set)
        draws = (("en", self.rows), ("uk", lesson.groups("uk", 17)))
        for code, (part, key, items) in ((c, row) for c, rows in draws for row in rows):
            _, mode, task, source, target, _ = key.split(":")
            roles[target].add(part)
            self.assertIn(target, lesson.DOMAINS[part])
            if source != target:
                self.assertIn(source, lesson.DOMAINS["train"])
            self.assertEqual(mode, "local" if source == target else "cross")
            self.assertEqual(len(items), 32 if mode == "local" else 64)
            for item in items:
                self.assertEqual(item.tags, {f"lesson:{mode}", f"domain:{target}", f"source:{source}",
                                              f"principle:{task}"})
                info, bits = lesson.validate(code, item)
                self.assertEqual(info[:3], (task, lesson.words(code)["labels"][source], target))
                amount = info[3]
                values = [bits[2]]
                if bits[1]:
                    line = next(s for s in item.text.splitlines() if lesson.words(code)["labels"][source] in s)
                    _, rule = lesson._parse(code, "rule", line)
                    values.append(rule["e"])
                    self.assertNotEqual(values[0], values[1])
                for n in values:
                    owners[task, amount, n].add(part)
                    self.assertEqual(lesson._owners(task, amount)[n], part)
                    self.assertNotEqual(n, bits[3])
                    if task == "shift":
                        self.assertNotIn(bits[3], (n+amount, n-amount))
        self.assertTrue(all(len(parts) == 1 for parts in owners.values()))
        self.assertEqual(roles, {d: {p} for p, ds in lesson.DOMAINS.items() for d in ds})

    def test_available_values_for_all_parameters(self):
        for task, params in (("shift", range(2, 10)), ("mark", range(34, 70))):
            for amount, part in product(params, lesson.DOMAINS):
                values = [n for n, owner in lesson._owners(task, amount).items() if owner == part]
                if task == "shift":
                    examples = [x for x in values if 25 <= x <= 80]
                    self.assertTrue(examples)
                    for e in examples:
                        self.assertGreaterEqual(sum(abs(v-e) > 2*amount for v in values), 2)
                else:
                    self.assertGreaterEqual(sum(x < amount for x in values), 2)
                    self.assertGreaterEqual(sum(x > amount for x in values), 2)

    def test_every_intervention_changes_only_the_intended_answer(self):
        for _, key, items in self.rows:
            grid = {}
            task = key.split(":")[2]
            for item in items:
                info, axes = lesson.validate("en", item)
                up, example, value, page, steps, reverse = axes
                answer = item.text.splitlines()[-1]
                if task == "shift":
                    expected = value + (1 if up != reverse else -1)*info[3]
                    self.assertEqual(answer, f"< {expected}.")
                else:
                    upper = value > info[3]
                    expected = (upper == up) != reverse
                    self.assertEqual(answer, "< Yes." if expected else "< No.")
                grid[axes] = answer
            for (u, e, v, p, s, r), answer in grid.items():
                self.assertNotEqual(answer, grid[not u, e, v, p, s, r])
                if info[-1]:
                    self.assertNotEqual(answer, grid[u, e, v, p, s, not r])
                self.assertEqual(answer, grid[u, not e, v, p, s, r])
                self.assertEqual(answer, grid[u, e, v, p, not s, r])
                for other in grid:
                    if other[0] == u and other[-1] == r:
                        self.assertEqual(answer == grid[other], other[2] == v)

    def test_independent_examples_and_changed_links(self):
        # Handwritten turns with no metadata exercise all four inferences.
        for rule, link, adjustment, result in (
            ("In “Test scores” the program always adds or always subtracts the same amount. "
             "It changed 54 to 47.", "The same rule applies in “Parcel weights”.", "Subtract 7.", "31."),
            ("In “Test scores” the program always adds or always subtracts the same amount. "
             "It changed 54 to 47.", "In “Parcel weights” the program makes the opposite adjustment "
             "by the same amount.", "Add 7.", "45."),
            ("In “Test scores” the program marks either all numbers above 40 or all numbers below it. "
             "It left 70 unmarked.", "The same rule applies in “Parcel weights”.", "Values below 40.", "Yes."),
            ("In “Test scores” the program marks either all numbers above 40 or all numbers below it. "
             "It left 70 unmarked.", "In “Parcel weights” the program marks the other side of the same "
             "threshold.", "Values above 40.", "No.")):
            task = "mark" if adjustment.startswith("Values") else "shift"
            step = lesson.words("en")["step"][task][0]
            ask = lesson.words("en")["ask"][task][0]
            text = (f"The log is open at page 12.\n{rule}\n{link}\nThe new parcel weighs 38 kg.\n"
                    f"> {step}\n< {adjustment}\n> {ask}\n< {result}")
            item = corpus.Item("lesson", text=text)
            lesson.validate("en", item)
            for broken in (text.replace("Parcel weights", "Race times"), text.replace(adjustment, "Wrong."),
                           text.replace(f"< {result}", "< Wrong."), text.replace(link+"\n", "")):
                with self.assertRaises(ValueError):
                    lesson.validate("en", replace(item, text=broken))

    def test_reject_incomplete_or_mixed_groups(self):
        first, second = self.rows[0][2], self.rows[-1][2]
        for group in ([], first[:-1], first+[first[0]], first[1:]+[second[0]], first[1:]+[first[-1]]):
            with self.assertRaises(ValueError):
                lesson.validate_group("en", group)

    def test_seed_controls_content_and_order(self):
        self.assertEqual(self.rows, list(lesson.groups("en", 0)))
        self.assertNotEqual(self.rows[0][2], next(lesson.groups("en", 13))[2])


if __name__ == "__main__":
    unittest.main()
