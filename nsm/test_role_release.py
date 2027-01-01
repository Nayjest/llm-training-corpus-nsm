"""Semantic and text-level checks on the two-by-two role interventions."""
from collections import Counter
from dataclasses import replace
import random
import re
import unittest

from nsm import role_release as roles
from nsm.core import contrast, corpus
from nsm.core.contrast import binding
from nsm.core.contrast.world import Family
from nsm.core.dialogue import reserved
from nsm.core.realize import Language


def table(items):
    rows = {}
    for item in items:
        story, qa = item.text.rsplit("\n> ", 1)
        question, answer = qa.split("\n< ")
        rows.setdefault(story, {})[question] = answer
    return rows


def bag(text):
    return Counter(re.findall(r"\w+", text.casefold()))


class RoleRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.english = list(roles.groups("en", 0))
        cls.samples = {k.split(":")[1]: items for _, k, items in cls.english}

    def test_six_languages_groups_and_shortcuts(self):
        self.assertGreaterEqual(len(set(roles.MECHANISMS)), 20)
        expected = {key: part for part, key, _ in self.english}
        want = {(name, split): count for name in roles.MECHANISMS
                for split, count in {"train": 28, "valid": 2, "probe": 2}.items()}
        for code in Language.available():
            groups = self.english if code == "en" else roles.groups(code, 0)
            counts, same_words = Counter(), Counter()
            families, prompts = set(), set()
            for part, key, items in groups:
                kind, name, identity = key.split(":")
                counts[name, part] += 1
                self.assertEqual(kind, "roles")
                self.assertEqual(expected[key], part)
                self.assertNotIn(identity, families)
                families.add(identity)
                self.assertEqual(len(items), 4)
                for i, item in enumerate(items):
                    self.assertEqual(item.type, kind)
                    self.assertEqual(item.draw, f"{key}:{i}")
                    self.assertEqual(item.tags, {f"roles:{name}"})
                    self.assertGreater(item.layer, 0)
                    self.assertFalse(reserved(code).shows(item))
                    prompt = item.text.rsplit("\n< ", 1)[0]
                    self.assertNotIn(prompt, prompts)
                    prompts.add(prompt)
                # The query alone cannot select the changed answer. The
                # instruction to flip both answers also fails on every grid.
                rows = table(items)
                a, b = rows
                self.assertEqual(rows[a].keys(), rows[b].keys())
                self.assertEqual(len(rows[a]), 2)
                self.assertEqual(sum(rows[a][q] != rows[b][q] for q in rows[a]), 1)
                if part == "train" and bag(a) == bag(b):
                    same_words[name] += 1
            self.assertEqual(counts, want)
            self.assertTrue(families.isdisjoint(roles._prior(code, 0)))
            # A large subset also defeats a bag of words. Inflected names
            # and changed verbs need not have identical surface forms.
            # Only compare the native interventions. The six former
            # composite templates used two unrelated assertions.
            required = {"opening-stock", "entry", "stay", "start-square", "wiring",
                        "operator", "premise-owner", "prior-winner", "current-player",
                        "first-return", "shift-order"}
            self.assertLessEqual(required, same_words.keys())
            self.assertGreaterEqual(sum(same_words.values()), 274)

    def test_native_ownership_and_no_reuse_of_binding_pairs(self):
        native = {(a, b): part for part in contrast.SPLITS for a, b in binding.pairs(part)}
        by_id = {Family(("binding", a, b), {}, ()).id: (a, b) for a, b in native}
        prior = roles._prior("en", 0)
        for part, key, _ in self.english:
            _, name, identity = key.split(":")
            if name == "shift-order":
                pair = by_id[identity]
                self.assertEqual(native[pair], part)
                for task in binding.TASKS:
                    self.assertNotIn(Family((task, *pair), {}, ()).id, prior)
        rng = random.Random(13)
        for name in roles.MECHANISMS:
            if name != "shift-order":
                pair = None
                while pair is None:
                    pair = roles._worlds(rng, name)
                family, _, other, _ = pair
                self.assertEqual(family.key, other.key)
                self.assertEqual(family.split, other.split)

    def test_exchange_one_factor(self):
        rng = random.Random(22)
        for name in ("entry", "stay"):
            _, left, _, right = roles._worlds(rng, name)
            for index in (1, 2):
                old = [fact.args[index] for fact in left.facts]
                new = [fact.args[index] for fact in right.facts]
                self.assertNotEqual(old[0], old[1])
                self.assertEqual(new, old[::-1] if index == (1 if name == "entry" else 2) else old)
        for name in ("opening-stock", "start-square"):
            _, left, _, right = roles._worlds(rng, name)
            self.assertEqual(left.facts[0].args, right.facts[0].args[::-1])
            self.assertEqual(left.events, right.events)
        # A circuit has two distinct interventions. One reassigns the
        # wiring, the other leaves it alone and exchanges the performers.
        for name in ("operator", "wiring"):
            a, b = table(self.samples[name])
            rule, actions = a.split(". ", 1)
            other, presses = b.split(". ", 1)
            self.assertEqual(rule == other, name == "operator")
            self.assertEqual(actions == presses, name == "wiring")

    def test_replay_and_corruption(self):
        for items in self.samples.values():
            # Reload without tags, draw id or any other answer metadata.
            raw = corpus.loads(corpus.dumps(items))
            roles.validate_group("en", raw[::-1])
            with self.assertRaisesRegex(ValueError, "incorrect role answer"):
                roles.validate("en", replace(raw[0], text=raw[0].text + "?"))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                roles.validate_group("en", raw[:-1])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                roles.validate_group("en", [*raw, raw[0]])
        items = self.samples["shift-order"]
        rows = table(items)
        a, b = rows
        changed, = [q for q in rows[a] if rows[a][q] != rows[b][q]]
        wrong = f"{b}\n> {changed}\n< {rows[a][changed]}"
        with self.assertRaisesRegex(ValueError, "incorrect role answer"):
            roles.validate("en", replace(items[0], text=wrong))

    def test_controls_share_the_same_situation(self):
        for _, _, items in self.english:
            self.assertTrue(all(not i.text.startswith("1. ") for i in items))

    def test_repeatable(self):
        self.assertEqual(next(roles.groups("en", 0)), self.english[0])
