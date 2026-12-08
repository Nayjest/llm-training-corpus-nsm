"""python -m unittest nsm.test_release

The release writes its tables into the docs, so the same datasets must
give the same tables under any hash seed: packs with equal counts go by
name, never by the order of a set.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from nsm import coverage, release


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


if __name__ == "__main__":
    unittest.main()
