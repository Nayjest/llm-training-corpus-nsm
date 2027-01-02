"""Visible status, grouped routing and language independence of cancellations."""
from collections import Counter
from dataclasses import replace
import unittest

from nsm import cancellation_release as cancellation, release
from nsm.core import corpus
from nsm.core.realize import Language


class Cancellation(unittest.TestCase):
    def test_release(self):
        self.assertEqual(release.group_adapters().count(cancellation), 1)
        owners = None
        for code in Language.available():
            data = cancellation.words(code)
            openings = [line for part in release.PARTS for line in data[part]]
            self.assertEqual(len(set(openings)), len(openings))
            held = release.Held.of(Language.load(code))
            for seed in (0, 71):
                groups = list(cancellation.groups(code, seed))
                ids = [(part, key) for part, key, _ in groups]
                if owners is None:
                    owners = ids
                self.assertEqual(ids, owners)
                for part, key, pair in groups:
                    cancellation.validate_group(code, corpus.loads(corpus.dumps(pair))[::-1])
                    self.assertIn(pair[0].text.splitlines()[0], data[part])
                    self.assertEqual(sum(row.text.endswith("\n< 0.") for row in pair), 1)
                records = []
                counts = release.add_groups(records, groups, held)["composed"]
                self.assertEqual(counts, dict(generated=328, train=252, valid=42, probe=34))
                self.assertEqual(Counter(release.split_of(i, held) for i in records),
                                 dict(train=252, valid=42, probe=34))
                answers = Counter(i.text.splitlines()[-1] for i in records)
                self.assertEqual(answers, {"< 0.": 164, **{f"< {n}.": 41 for n in range(2, 6)}})

    def test_reject_damaged_pairs(self):
        it = cancellation.groups("uk", 0)
        _, _, (booked, waiting) = next(it)
        _, _, (_, other) = next(it)
        for pair in ([booked], [booked, booked], [booked, other]):
            with self.assertRaises(ValueError):
                cancellation.validate_group("uk", pair)
        lines = booked.text.splitlines()
        for index, wrong in enumerate(["?", waiting.text.splitlines()[1], "?", "> ?", "< 0."]):
            bad = lines.copy()
            bad[index] = wrong
            with self.assertRaises(ValueError):
                cancellation.validate_group("uk", [replace(booked, text="\n".join(bad)), waiting])
