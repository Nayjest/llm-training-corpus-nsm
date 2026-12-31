"""The composition probe's records (nsm.core.pretend.composition): every pair is
one no training record states, every value stands in training, and each record's
lookups are the world's value and the false values training tells of its place.

    python -m unittest nsm.test_composition
"""

from __future__ import annotations

import unittest

from nsm.core import known, pretend
from nsm.core.realize import Language


class TestComposition(unittest.TestCase):
    def test_no_pair_is_one_a_record_states(self):
        stated = {(r.rel, r.key, r.fake) for r in pretend.made()}
        told = pretend.seen()
        for r in pretend.composition():
            self.assertNotIn((r.rel, r.key, r.fake), stated)
            self.assertNotEqual(r.fake, known.value(r.rel, r.key))
            self.assertNotIn(r.fake, told[(r.rel, r.key)])

    def test_every_value_stands_in_training(self):
        for r in pretend.composition():
            trained = {known.value(r.rel, k) for k in known.keys(r.rel)} | {
                m.fake for m in pretend.made() if m.rel == r.rel}
            self.assertIn(r.fake, trained)

    def test_its_size_and_draws_are_fixed(self):
        made = pretend.composition()
        self.assertEqual(made, pretend.composition())
        for rel in pretend.RELS:
            self.assertEqual(sum(r.rel == rel for r in made), pretend.COMP_PER * len(known.keys(rel)))
        self.assertEqual(len({r.draw for r in made}), len(made))

    def test_records_and_their_lookups(self):
        lang = Language.load("uk")
        trained = {text for _, text in pretend.records(lang)}
        told = pretend.seen()
        for r, (text, lookups) in zip(pretend.composition(), pretend.composition_records(lang)):
            lines = text.split("\n")
            self.assertEqual(lines[2], f"< {pretend.answered(lang, r.rel, r.fake)}")
            self.assertEqual(lookups[0], pretend.answered(lang, r.rel, known.value(r.rel, r.key)))
            self.assertEqual(lookups[1:], [pretend.answered(lang, r.rel, v) for v in sorted(told[(r.rel, r.key)])])
            self.assertNotIn(lines[2][2:], lookups)
            self.assertNotIn(text, trained)


if __name__ == "__main__":
    unittest.main()


class TestMore(unittest.TestCase):
    """pretend.more: geography records past `made`'s that keep the probe unseen."""

    def test_no_new_pair_is_made_s_or_the_probe_s(self):
        made = {(r.rel, r.key, r.fake) for r in pretend.made()}
        probe = {(r.rel, r.key, r.fake) for r in pretend.composition()}
        for r in pretend.more(8):
            self.assertNotIn((r.rel, r.key, r.fake), made | probe)
            self.assertNotEqual(r.fake, known.value(r.rel, r.key))

    def test_each_fact_reaches_per_values_where_it_has_them(self):
        told, extra = pretend.seen(), {}
        for r in pretend.more(8):
            extra[(r.rel, r.key)] = extra.get((r.rel, r.key), 0) + 1
        for rel in ("capital", "language"):
            for key in known.keys(rel):
                self.assertEqual(len(told[(rel, key)]) + extra.get((rel, key), 0), 8)

    def test_per_at_made_s_own_only_fills_its_repeats(self):
        told = pretend.seen()                  # where made drew one value twice, a fact has fewer
        for r in pretend.more(pretend.PER):
            self.assertLess(len(told[(r.rel, r.key)]), pretend.PER)

    def test_its_texts_are_new(self):
        lang = Language.load("uk")
        trained = {text for _, text in pretend.records(lang)}
        texts = pretend.more_records(lang, 8)
        self.assertEqual(len(texts), len(pretend.more(8)))
        self.assertFalse(trained & set(texts))
