"""Fresh records and a found length: what a pool adds to the release's train, and
when the plateau rule stops a run.

    python -m unittest training.test_fresh
"""

from __future__ import annotations

import unittest
import zlib
from collections import Counter
from dataclasses import dataclass

from nsm import release
from nsm.core.realize import Language
from training import pool
from training.train import Plateau


@dataclass
class Drawn:
    text: str
    type: str = "false_belief"
    plain: str = ""
    tags: tuple = ()
    word: str = ""


def goes_to(split: str, stem: str) -> str:
    """A text that the release's hash puts in `split`."""
    for i in range(1000):
        text = f"{stem} {i}."
        if (zlib.crc32(text.encode("utf-8")) % release.VALID_EVERY == 0) == (split == "valid"):
            return text
    raise AssertionError(split)


class Fresh(unittest.TestCase):
    def setUp(self):
        self.held = release.Held.of(Language.load("en"))

    def test_keeps_what_train_would_have(self):
        text = goes_to("train", "Ann found the key")
        self.assertEqual([d.text for d in pool.fresh([Drawn(text)], self.held, set())], [text])

    def test_drops_what_valid_would_have(self):
        self.assertEqual(pool.fresh([Drawn(goes_to("valid", "Ann found the key"))], self.held, set()), [])

    def test_drops_what_probe_would_have(self):
        text = goes_to("train", "Ann took the medicine")       # a held card's word
        self.assertEqual(pool.fresh([Drawn(text)], self.held, set()), [])

    def test_drops_a_text_of_the_release(self):
        text = goes_to("train", "Ann found the key")
        self.assertEqual(pool.fresh([Drawn(text)], self.held, {text}), [])

    def test_two_texts_of_one_plain_are_one(self):
        a, b = goes_to("train", "Ann found the key"), goes_to("train", "Bob found the key")
        got = pool.fresh([Drawn(a, plain="X found the key"), Drawn(b, plain="X found the key")],
                         self.held, set())
        self.assertEqual(len(got), 1)

    def test_fixed_types_are_the_one_pass_and_dictionary_types(self):
        self.assertIn("arithmetic", pool.FIXED)
        self.assertIn("defrule", pool.FIXED)
        self.assertNotIn("talk", pool.FIXED)


class Shares(unittest.TestCase):
    """A fresh pool (`--fresh`) keeps every type's share of the release: a drawn type of n
    release records has K·n reads an epoch over the records the pool has of it."""

    def test_reads_keep_a_types_share(self):
        k = 4
        kinds = ["sums"] * 6 + ["clock"] * 3 + ["feed_dog"] * 5 + ["sums"] * 17 + ["clock"] * 1
        texts = [f"text {i}" for i in range(len(kinds))]
        reads = pool.spread(kinds, texts, k, Counter({"sums": 6, "clock": 3}))
        total = Counter()
        for kind, n in zip(kinds, reads):
            total[kind] += n
        self.assertEqual(total, Counter({"sums": k * 6, "clock": k * 3, "feed_dog": 5}))
        self.assertEqual(Counter(n for kind, n in zip(kinds, reads) if kind == "sums"), {1: 22, 2: 1})  # 24 over 23
        self.assertEqual(sorted(n for kind, n in zip(kinds, reads) if kind == "clock"), [3, 3, 3, 3])
        self.assertEqual(reads, pool.spread(kinds, texts, k, Counter({"sums": 6, "clock": 3})))

    def test_a_fresh_pool_repeats_only_what_is_renewed_otherwise(self):
        self.assertNotIn("arithmetic", pool.fixed(True))
        self.assertIn("arithmetic", pool.fixed(False))
        for kind in ("access", "structured", "defrule", "contrast", "roles"):
            self.assertIn(kind, pool.fixed(True))
        self.assertEqual(set(pool.DRAWN) | pool.OWN, set(release.ONE_PASS))
        self.assertNotEqual(pool.folder("0.39.0", 10, True), pool.folder("0.39.0", 10))


class Plateaus(unittest.TestCase):
    def test_gains_keep_it_going(self):
        p = Plateau({"patience": 2, "min_gain": 0.01}, 0.2)
        for step, acc in enumerate([0.5, 0.6, 0.7, 0.8], start=1):
            self.assertIsNone(p.seen(acc, step * 100))

    def test_stops_after_patience_without_a_gain(self):
        p = Plateau({"patience": 2, "min_gain": 0.01}, 0.2)
        self.assertIsNone(p.seen(0.70, 1000))
        self.assertIsNone(p.seen(0.705, 2000))
        self.assertEqual(p.seen(0.708, 3000), 3750)      # decays over the last fifth: 3000 / 0.8
        self.assertIsNone(p.seen(0.70, 4000))            # stops once

    def test_a_gain_resets_the_wait(self):
        p = Plateau({"patience": 2, "min_gain": 0.01}, 0.2)
        p.seen(0.70, 1000)
        p.seen(0.70, 2000)
        self.assertIsNone(p.seen(0.75, 3000))
        self.assertIsNone(p.seen(0.75, 4000))
        self.assertEqual(p.seen(0.75, 5000), 6250)

    def test_resumes_where_it_was(self):
        p = Plateau({"patience": 2, "min_gain": 0.01}, 0.2)
        p.seen(0.70, 1000)
        p.seen(0.70, 2000)
        again = Plateau({"patience": 2, "min_gain": 0.01}, 0.2, p.state())
        self.assertEqual(again.seen(0.70, 3000), 3750)


if __name__ == "__main__":
    unittest.main()
