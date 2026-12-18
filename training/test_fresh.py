"""Fresh records and a found length: what a pool adds to the release's train, and
when the plateau rule stops a run.

    python -m unittest training.test_fresh
"""

from __future__ import annotations

import unittest
import zlib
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
