"""Static draws follow the live generators' structural train/held boundaries."""
from collections import Counter
from dataclasses import replace
from itertools import islice
import unittest

from nsm import transfer_release as release
from nsm.core import contrast, corpus, dialogue
from nsm.core.contrast import binding, dependency, equivalent, panels
from nsm.core.contrast.world import Family
from nsm.core.dialogue import replay
from nsm.core.dialogue.split import family, held, transfer_key


class StaticTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(release.groups("en", 0))
        cls.by_key = {key: (part, items) for part, key, items in cls.rows}

    def test_release_metadata_and_replay(self):
        self.assertEqual(len(self.rows), len(self.by_key))
        texts = set()
        counts = Counter()
        for part, key, items in self.rows:
            kind, cell, identity = key.split(":")
            self.assertTrue(identity and items)
            self.assertIn(part, contrast.SPLITS)
            counts[part, kind, cell] += len(items)
            for i, item in enumerate(items):
                self.assertEqual(item.type, kind)
                self.assertEqual(item.tags, {f"{kind}:{cell}"})
                self.assertEqual(item.draw, f"{key}:{i}")
                self.assertTrue(item.closed and not item.word and not item.outside)
                self.assertNotIn("\n\n", item.text)
                self.assertNotIn(item.text, texts)
                self.assertFalse(dialogue.reserved("en").shows(item))
                texts.add(item.text)
                release.validate("en", item)
        for part in contrast.SPLITS:
            for op in dialogue.OPS:
                self.assertEqual(counts[part, "dialogue", op], 128 if part == "train" else 4)
            for domain in release.DOMAINS:
                present = domain != panels.HELD or part == "probe"
                self.assertEqual(bool(counts[part, "contrast", domain]), present)
        for task in panels.TRAIN:
            self.assertEqual(counts["train", "contrast", task], 144)

    def test_all_contrast_families_are_complete(self):
        # Reconstruct each batch before release conversion, including the
        # precise rotation of direct, inverse and implicit formulations.
        seen = set()
        for part in contrast.SPLITS:
            for domain in release.DOMAINS:
                count = release._count(domain, part)
                if not count:
                    continue
                source = release._batches("en", domain, "transfer-release-v1:0", part)
                for batch in source:
                    key = f"contrast:{domain}:{batch.family.id}"
                    if key in seen:
                        continue
                    seen.add(key)
                    owner, items = self.by_key[key]
                    self.assertEqual(owner, batch.family.split)
                    self.assertEqual([i.text for i in items], [c.text for c in batch.cases])
                    self.assertEqual([i.layer for i in items], [c.topics[1] for c in batch.cases])
                    count -= 1
                    if not count:
                        break
                self.assertEqual(count, 0)
        self.assertEqual(seen, {k for k in self.by_key if k.startswith("contrast:")})

    def test_wording_cycle(self):
        games = list(islice(contrast.stream("en", "dependency", "transfer-release-v1:0"),
                            release.FAMILIES["dependency"]))
        variants = Counter((b.surface.form, b.surface.reading) for b in games)
        for form in dependency.FORMS:
            self.assertEqual(variants[form, None], 4)
            for rule in equivalent.RULES:
                self.assertEqual(variants[form, rule], 1)
        for domain in equivalent.COMPARISONS:
            books = list(islice(contrast.stream("en", domain, "transfer-release-v1:0"),
                                release.FAMILIES[domain]))
            self.assertEqual(sum(b.surface.reading == "not" for b in books), len(books)//2)
        self.assertNotIn("closing", dependency.schedule("train"))
        self.assertIn("closing", dependency.schedule("probe"))

    def test_dialogue_holdouts_and_substitutions(self):
        collected = {(p, i.text): k for p, k, items in self.rows
                     for i in items if i.type == "dialogue"}
        for op in dialogue.OPS:
            for testing in (False, True):
                source = dialogue.stream("en", op, "transfer-release-v1:0", testing=testing)
                wanted = 8 if testing else 128
                for c in islice(source, 512):
                    group = Family(family(c.scene), {}, ())
                    part = "train"
                    if testing:
                        part = "valid" if int(group.id[-2:], 16) % 2 else "probe"
                    key = collected.pop((part, c.text), None)
                    if key is None:
                        continue
                    self.assertEqual(key, f"dialogue:{op}:{group.id}")
                    self.assertEqual(held(c.scene), testing)
                    if c.scene[0] == "transfer":
                        self.assertEqual(group.split, part)
                    if op == "what_if":
                        move, fields, _ = replay.parse("en", replay.requests("en", "stock"),
                                                       c.turns[c.focus][0])
                        if move == "instead":
                            scene = transfer_key(*c.scene[1:3], int(fields["n"]))
                            self.assertEqual(Family(scene, {}, ()).split, part)
                    wanted -= 1
                    if not wanted:
                        break
                self.assertEqual(wanted, 0)
        self.assertFalse(collected)

    def test_fresh_training_does_not_consume_release_holdouts(self):
        # Check canonical ids, independently of language, wording and seed.
        held_ids = {k.split(":")[-1] for p, k, _ in self.rows if p != "train"}
        train_ids = {k.split(":")[-1] for p, k, _ in self.rows if p == "train"}
        self.assertTrue(train_ids.isdisjoint(held_ids))
        for op in dialogue.OPS:
            for case in islice(dialogue.stream("uk", op, 73), 16):
                self.assertNotIn(Family(family(case.scene), {}, ()).id, held_ids)
        for domain in (*contrast.DOMAINS, "journal", *panels.TRAIN, *binding.TASKS):
            for batch in islice(release._batches("uk", domain, "73:uk", "train"), 2):
                self.assertNotIn(batch.family.id, held_ids)

    def test_answers_are_checked_without_metadata(self):
        samples = {}
        for _, key, items in self.rows:
            samples.setdefault(key.split(":")[1], items[0])
        recovered = corpus.loads(corpus.dumps(list(samples.values())))
        for item, bare in zip(samples.values(), recovered, strict=True):
            self.assertEqual(bare, replace(item, tags=frozenset(), draw=""))
            release.validate("en", bare)
            with self.assertRaises(ValueError):
                release.validate("en", replace(bare, text=bare.text.rsplit("< ", 1)[0]+"< WRONG."))
            with self.assertRaises(ValueError):
                release.validate("en", replace(bare, text=""))

    def test_same_seed_same_draws(self):
        def draw(seed):
            return list(islice(release.groups("uk", seed), 5))
        self.assertEqual(draw(11), draw(11))
        self.assertNotEqual(draw(11), draw(12))


if __name__ == "__main__":
    unittest.main()
