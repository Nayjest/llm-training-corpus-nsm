"""Checks on the released branches and the new questions they support."""
from collections import Counter, defaultdict
from dataclasses import replace
import unittest

from nsm import branch_release, composed_release, guided_release
from nsm.core.realize import Language


class Questions(unittest.TestCase):
    def test_splits_and_independent_questions(self):
        for code in Language.available():
            source = {key: (part, {i.text for i in items})
                      for part, key, items in branch_release.groups(code, 0)}
            counts = Counter()
            for part, key, items in guided_release.groups(code, 0):
                owner, originals = source[key.replace("guided/", "branch/")]
                self.assertEqual(part, owner)
                counts[part] += len(items)
                standalone = originals | {i.text for i in items if i.text.count("\n> ") == 1}
                self.assertEqual(len(standalone), 20)
                for item in items:
                    if "guided:steps" in item.tags:
                        text, turns = guided_release.read_turns(code, item)
                        self.assertEqual(len(turns), 4)
                        for q, a in turns:
                            self.assertIn(f"{text}\n> {q}\n< {a}", standalone)
            self.assertEqual(counts, {s: 32 * n for s, n in branch_release.QUOTAS.items()})

    def test_request_alone_never_moves_an_item(self):
        for code in Language.available():
            counts = Counter()
            for part, key, items in composed_release.groups(code, 0):
                self.assertEqual(part, branch_release.split(*key.split("/")[-1].split("+")))
                counts[part] += len(items)
                by_text = defaultdict(lambda: defaultdict(list))
                for item in items:
                    text, ((_, a),) = guided_release.read_turns(code, item)
                    tag, = [t for t in item.tags if t.startswith("composed:")]
                    by_text[text][tag].append(a)
                self.assertEqual(Counter(len(s.splitlines()) for s in by_text), {8: 2, 9: 4, 10: 2})
                for text, answers in by_text.items():
                    before, after = answers["composed:first"], answers["composed:holder"]
                    self.assertEqual(len(set(before)), 2)
                    changes = sum(x != y for x, y in zip(before, after, strict=True))
                    self.assertEqual(changes, len(text.splitlines()) - 8)
            self.assertEqual(counts, {s: 32 * n for s, n in branch_release.QUOTAS.items()})

    def test_corrupt_answers_and_missing_groups(self):
        for adapter in (guided_release, composed_release):
            _, _, items = next(adapter.groups("en", 3))
            with self.assertRaises(ValueError):
                adapter.validate_group("en", items[:-1])
            wrong = replace(items[0], text=items[0].text.rpartition("\n< ")[0] + "\n< Nobody.")
            with self.assertRaises(ValueError):
                adapter.validate_group("en", [wrong, *items[1:]])

    def test_out_of_order_gift(self):
        _, _, items = next(composed_release.groups("en", 0))
        text = next(i.text for i in items if "\n9. " in i.text)
        lines = text.splitlines()
        gift = next(i for i, line in enumerate(lines) if " gave " in line)
        lines[6], lines[gift] = "6. " + lines[gift][3:], f"{gift}. " + lines[6][3:]
        with self.assertRaisesRegex(ValueError, "before request"):
            composed_release._replay("en", "\n".join(lines[:-2]))
