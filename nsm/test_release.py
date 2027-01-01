"""python -m unittest nsm.test_release

The release writes its tables into the docs, so the same datasets must
give the same tables under any hash seed: packs with equal counts go by
name, never by the order of a set. And `probe` holds what the text
shows, not what the scene had: a record that never says the held-out
thing stays in train. Records come in level order, a level's
definitions first, and `records.yaml` keeps a word a word for any YAML
reader. Read the committed splits and check their record boundaries
once a release is available, and that the generator builds the access
inventories its `stats.json` pins: training rebuilds them with the
generator at the release's tag (training/access_pool.py).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nsm import coverage, release
from nsm.core import corpus, names, yamlio
from nsm.core.access import pool
from nsm.core.corpus import Item
from nsm.core.realize import Language
from nsm.core.story import Concept, Entity, Prop
from nsm.test_edges import edged, named

RELEASE_PENDING = os.environ.get("NSM_RELEASE_PENDING") == "1"
PARTS = ("train", "valid", "probe")


class BookSupplements(unittest.TestCase):
    def test_release_pins(self):
        # CI checks out the generator without the book collection.
        with tempfile.TemporaryDirectory() as tmp, patch.object(release, "REPO", Path(tmp)):
            quality = Path(tmp) / "civilization_books" / "quality"
            quality.mkdir(parents=True)
            self.assertIsNone(release.book_supplement("0.28.0"))
            (quality / "constitutions.jsonl").write_bytes(b"first\n")
            first = dict(manifest="quality/constitutions.jsonl", sha256=hashlib.sha256(b"first\n").hexdigest())
            self.assertEqual(release.book_supplement("0.29.0"), first)
            self.assertEqual(release.book_supplement("0.30.0"), first)
            (quality / "readings.jsonl").write_bytes(b"next\n")
            second = dict(manifest="quality/readings.jsonl", sha256=hashlib.sha256(b"next\n").hexdigest())
            self.assertEqual(release.book_supplement("0.31.0"), [first, second])


@unittest.skipIf(RELEASE_PENDING, "the release comes in a pull request of its own")
class Committed(unittest.TestCase):

    def test_records(self):
        found = [f"{code} {item.type} {item.word}: {item.text!r}"
                 for code in Language.available()
                 for item in corpus.load(release.OUT / code / "records.yaml")
                 if edged(item.text)]
        if found:
            self.fail(named(found))

    def test_one_blank_line_between_records(self):
        found = []
        for code in Language.available():
            for part in PARTS:
                text = (release.OUT / code / f"{part}.txt").read_text(encoding="utf-8")
                if not text.endswith("\n"):
                    found.append(f"{code}/{part}.txt: no line break at the end")
                found += [f"{code}/{part}.txt: {record!r}"
                          for record in text[:-1].split("\n\n") if edged(record)]
        if found:
            self.fail(named(found))

    def test_access_pins(self):
        # Training rebuilds each pool with the generator at the release's
        # tag, so that generator must build what stats.json pins. A datasets
        # pull request rebased past a change like #560 (five concepts, 29
        # more questions a language) without a new release fails here.
        stats = json.loads((release.OUT / "stats.json").read_text(encoding="utf-8"))
        pinned = {code: s["access_pool"] for code, s in stats["languages"].items() if "access_pool" in s}
        with ProcessPoolExecutor() as workers:
            built = dict(zip(pinned, workers.map(pool.pin, pinned, [p["seed"] for p in pinned.values()])))
        wrong = [f"{code}: {built[code]['records']} ({built[code]['sha256'][:12]}), "
                 f"pinned {pin['records']} ({pin['sha256'][:12]})"
                 for code, pin in pinned.items() if built[code] != pin]
        if wrong:
            self.fail("the generator builds other access inventories than stats.json pins:\n"
                      + "\n".join(wrong))


class TiesByName(unittest.TestCase):

    def test_pack_table(self):
        stats = {"languages": {
            "en": {"packs": {"zeta": 5, "alpha": 5, "mid": 5, "beta": 7}},
            "uk": {"packs": {"mid": 5, "zeta": 5, "alpha": 5, "beta": 7}}}}
        rows = release.coverage_table(stats).splitlines()[2:6]
        self.assertEqual([row.split("`")[1] for row in rows], ["beta", "alpha", "mid", "zeta"])

    def test_pack_counts(self):
        library = SimpleNamespace(scenarios={
            name: SimpleNamespace(pack=name) for name in ("zeta", "alpha", "beta")})
        items = [SimpleNamespace(type=t) for t in ("zeta", "alpha", "beta", "beta", "other")]
        self.assertEqual(list(coverage.packs(items, library).items()),
                         [("beta", 2), ("alpha", 1), ("zeta", 1)])


class Objects(unittest.TestCase):

    def test_a_skill_and_a_name_are_named_by_their_words(self):
        library = SimpleNamespace(objects={"thing": ["ball"], "skill": ["read"],
                                           "name": ["name_whiskers", "name_rex"]})
        lang = Language.load("uk")
        tokens = set(coverage.tokens_of(["Оля вчила його читати. Тепер кота звали Вусик."]))
        self.assertEqual(coverage.objects(lang, library, tokens),
                         {"named": 2, "of": 4, "never": ["ball", "name_rex"]})


class Probe(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.held = {code: release.Held.of(Language.load(code)) for code in ("en", "uk")}

    def split(self, text, tags=(), word="", type="x", code="en"):
        item = Item(type=type, text=text, tags=frozenset(tags), word=word)
        return release.split_of(item, self.held[code])

    def test_group_admission_and_split(self):
        held = self.held["en"]
        items = [Item("story", text="Already in train.")]

        def pair(a, b):
            return [Item("dialogue", text=t) for t in (a, b)]

        stats = release.add_groups(items, [
            ("train", "a", pair("One.", "Already in train.")),
            ("train", "b", pair("One.", "A new medicine.")),
            ("valid", "c", pair("One.", "Two.")),
            ("probe", "d", pair("Three.", "Three.")),
            ("probe", "e", pair("Four.", "Five.")),
        ], held)
        self.assertEqual(stats["dialogue"], {"generated": 10, "duplicate": 4, "held": 2, "valid": 2, "probe": 2})
        self.assertEqual([release.split_of(i, held) for i in items[1:]], ["valid", "valid", "probe", "probe"])
        self.assertEqual([i.draw for i in items[1:]], ["c:0", "c:1", "e:0", "e:1"])
        self.assertIn("group:c", items[1].tags)

    def test_group_cannot_cross_splits(self):
        with self.assertRaises(ValueError):
            release.add_groups([], [(s, "a", [Item("branch", text=s)]) for s in ("train", "valid")],
                               self.held["en"])

    def test_combination_by_the_text(self):
        # the scene had a red cup; the record asks only where the cup is
        self.assertNotEqual(self.split("> Is “Where is the cup?” a question?\n< Yes.",
                                       {"cup:red"}), "probe")
        self.assertEqual(self.split("Mary had a red cup.", {"cup:red"}), "probe")
        self.assertEqual(self.split("Оля мала червону чашку.", {"cup:red"}, code="uk"),
                         "probe")
        self.assertEqual(self.split("> 3 + 4 = ?\n< 7", {"sum:3+4"}), "probe")

    def test_a_definition_goes_to_train(self):
        # a text that its hash sends to valid, as both of "fair"'s once
        text = next(t for t in (f"> What does “fair” mean? {i}" for i in range(1000))
                    if release.zlib.crc32(t.encode("utf-8")) % release.VALID_EVERY == 0)
        self.assertEqual(self.split(text, type="story"), "valid")
        self.assertEqual(self.split(text, type="meaning", word="fair"), "train")

    def test_held_card(self):
        self.assertEqual(self.split("Who invented it?"), "probe")
        self.assertEqual(self.split("Хтось винайшов це.", code="uk"), "probe")
        self.assertEqual(self.split("> What does it mean?", word="medicine"), "probe")

    def test_held_scene(self):
        self.assertEqual(self.split("Mary had a key.", {"scene:false_belief"}), "probe")
        self.assertNotEqual(self.split("Mary had a key.", {"scene:learn_where"}), "probe")
        self.assertNotEqual(self.split("Mary had a cup.", {"scene:false_belief"}), "probe")

    def test_held_name(self):
        self.assertEqual(self.split("Софія дала Богданові грушу.", code="uk"), "probe")
        self.assertNotEqual(self.split("Emmanuel had a pear."), "probe")

    def test_unique(self):
        items = [Item(type="a", text="same"), Item(type="b", text="same"), Item(type="c", text="other")]
        self.assertEqual([i.type for i in release.unique(items)], ["a", "c"])

    def test_unique_by_the_slots_names(self):
        items = [Item(type="a", text="Іван", plain="Тарас"), Item(type="b", text="Петро", plain="Тарас")]
        self.assertEqual([i.type for i in release.unique(items)], ["a"])

    def test_unique_when_the_people_drawn_make_one_text(self):
        items = [Item(type="a", text="Іван", plain="Тарас"), Item(type="b", text="Іван", plain="Петро")]
        self.assertEqual([i.type for i in release.unique(items)], ["a"])

    def test_split_by_the_slots_names(self):
        lang = Language.load("uk")
        held = release.Held.of(lang)
        drawn = [n["name"] for n in names.pools(lang)[0].first["m"][:20]]
        for plain in ("Тарас знайшов ключ.", "Петро мав книжку.", "Оля зраділа.", "Іван спав.", "Леся пішла."):
            splits = {release.split_of(Item(type="a", text=f"{name} {plain}", plain=plain), held)
                      for name in drawn}
            self.assertEqual(len(splits), 1, plain)

    def test_held_names_are_found_and_train_has_none(self):
        lang = Language.load("uk")
        held = release.Held.of(lang)
        named = {n["name"] for n in lang.held_names}
        self.assertTrue(all(held.named(f"Тут {name}.") for name in named))
        marked = names.marked(lang)
        text = marked.fill("{a:nom} і {b:nom}", Prop("", {
            "a": Entity("a", Concept.PERSON, 0), "b": Entity("b", Concept.PERSON, 1)}))
        for seed in range(300):
            self.assertFalse(held.named(names.rename(marked, text, random.Random(seed))))
        told = names.marked(lang.with_held_names())
        self.assertTrue(all(held.named(names.rename(told, text, random.Random(seed)))
                            for seed in range(50)))


class Order(unittest.TestCase):

    def test_levels_then_definitions(self):
        items = [Item(type="false_belief", layer=2, draw="stories:0:1"),
                 Item(type="meaning", layer=2, draw="meaning:0"),
                 Item(type="arithmetic", layer=1, draw="arithmetic:0"),
                 Item(type="define", layer=3, draw="define:0:0"),
                 Item(type="talk", layer=0, draw="talk:0:0")]
        items.sort(key=lambda item: release.order_of(item, 0))
        self.assertEqual([i.type for i in items],
                         ["talk", "arithmetic", "meaning", "false_belief", "define"])

    def test_words_stay_words(self):
        records = [{"word": w} for w in ("on", "No", "true", "1", "2.5", "cup", "y")]
        text = yamlio.dumps(records)
        self.assertIn('word: "on"', text)
        self.assertIn('word: "2.5"', text)
        self.assertIn("word: cup", text)
        self.assertEqual(yamlio.loads(text), records)
        inline = ('- {name: Ada, gender: f, rare: true, n: -2, ratio: 0.5}\n'
                  '- {name: "a, b", forms: [a, {key: "x, y"}], rare: false}\n')
        self.assertEqual(yamlio.loads(inline), [
            {"name": "Ada", "gender": "f", "rare": True, "n": -2, "ratio": 0.5},
            {"name": "a, b", "forms": ["a", {"key": "x, y"}], "rare": False}])


if __name__ == "__main__":
    unittest.main()
