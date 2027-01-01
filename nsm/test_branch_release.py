"""Verify the released object swaps by reading each visible story and question."""
from collections import Counter
from dataclasses import replace
import random
import unittest
from unittest.mock import patch

from nsm import branch_release as branch, branches
from nsm.core import story
from nsm.core.contrast.world import library
from nsm.core.dialogue import reserved
from nsm.core.realize import Language


class BranchRelease(unittest.TestCase):
    def test_complete_aligned_groups(self):
        owners = {}
        for code in Language.available():
            lang = Language.load(code)
            held = reserved(code)
            counts = Counter()
            keys, texts, draws, narratives = set(), set(), set(), set()
            for owner, key, items in branch.groups(code, 0):
                _, plot, raw = key.split("/")
                x, y = raw.split("+")
                self.assertLess(x, y)
                self.assertEqual(owners.setdefault((x, y), owner), owner)
                self.assertEqual(branch.split(y, x), owner)
                self.assertNotIn(key, keys)
                keys.add(key)
                counts[plot, owner] += 1
                self.assertEqual(len(items), 8)
                sides = {}
                for item in items:
                    self.assertEqual(item.type, "branch")
                    self.assertIn(f"scene:{plot}", item.tags)
                    self.assertFalse(held.shows(item))
                    self.assertGreater(item.layer, 0)
                    self.assertEqual(item.plain, item.text)
                    self.assertNotIn(item.text, texts)
                    self.assertNotIn(item.draw, draws)
                    texts.add(item.text)
                    draws.add(item.draw)
                    text, turn = item.text.rsplit("\n> ", 1)
                    q, a = turn.split("\n< ")
                    sides.setdefault(text, {})[q] = a
                self.assertEqual(len(sides), 2)
                left, right = sides
                self.assertEqual(Counter(left.split()), Counter(right.split()))
                self.assertEqual(sides[left].keys(), sides[right].keys())
                self.assertEqual(len(sides[left]), 4)
                for q in sides[left]:
                    self.assertNotEqual(sides[left][q], sides[right][q])
                for side in sides.values():
                    self.assertEqual(Counter(side.values()), {lang.answers["yes"]: 2, lang.answers["no"]: 2})
                self.assertTrue(narratives.isdisjoint(sides))
                narratives.update(sides)
            expected = {(plot, split): n for plot in branches.SCENARIOS
                        for split, n in {"train": 64, "valid": 4, "probe": 4}.items()}
            self.assertEqual(counts, expected)
            for plot in branches.SCENARIOS:
                for i in range(4):
                    native = story.generate(library(), random.Random(i), plot)
                    prose = lang.render(native, False, random.Random(i), listed=True)
                    self.assertNotIn(prose, narratives)

    def test_group_integrity(self):
        _, _, items = next(branch.groups("en", 0))
        branch.validate_group("en", items[::-1])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            branch.validate_group("en", items[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            branch.validate_group("en", items[:-1] + items[:1])
        wrong = items[0].text.rsplit("\n< ", 1)[0] + "\n< " + items[4].text.rsplit("\n< ", 1)[1]
        with self.assertRaisesRegex(ValueError, "invalid object swap"):
            branch.validate_group("en", [replace(items[0], text=wrong), *items[1:]])
        bad = items[0].text.replace("\n4. ", "\n4. ? ")
        with self.assertRaisesRegex(ValueError, "final action"):
            branch.validate_group("en", [replace(items[0], text=bad), *items[1:]])
        changed = [replace(item, text="Different " + item.text) for item in items[:4]]
        with self.assertRaisesRegex(ValueError, "unmatched"):
            branch.validate_group("en", changed + items[4:])

    def test_move_relation_is_visible(self):
        text = ("William had a cup and a flower.\n1. William put the cup in a suitcase."
                "\n2. William put the flower in the suitcase.\n3. William went away."
                "\n4. James moved the cup onto the table.\n5. James moved the flower into a bag.")
        q = "Is the cup on the table?"
        self.assertEqual(branch.solve("en", text, q), "Yes.")
        self.assertEqual(branch.solve("en", text, "Is the flower on the table?"), "No.")
        under = text.replace("onto the table", "under the table")
        self.assertEqual(branch.solve("en", under, "Is the cup under the table?"), "Yes.")
        with self.assertRaisesRegex(ValueError, "unreadable"):
            branch.solve("en", under, q)

    def test_reproducible_and_atomic(self):
        first = next(branch.groups("en", 0))
        self.assertEqual(first, next(branch.groups("en", 0)))
        with patch.object(branch, "reserved") as held:
            held.return_value.shows.side_effect = lambda item: item.text == first[2][-1].text
            _, _, accepted = next(branch.groups("en", 0))
            self.assertTrue({item.text for item in first[2]}.isdisjoint(item.text for item in accepted))
        with patch.object(branch, "ATTEMPTS", 1), self.assertRaisesRegex(ValueError, "shortfall"):
            list(branch.groups("en", 0))
