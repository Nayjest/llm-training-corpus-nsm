"""python -m unittest training.test_languages

Every recipe trains on every language the datasets hold: a size is
measured on the whole corpus, and a language a release adds is trained
the moment it is released. A recipe that lists fewer fails here.
"""

from __future__ import annotations

import json
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Languages(unittest.TestCase):
    def test_every_recipe_trains_every_language(self) -> None:
        held = sorted(json.loads((ROOT / "datasets" / "stats.json").read_text("utf-8"))["languages"])
        configs = sorted((ROOT / "training" / "configs").rglob("*.toml"))
        self.assertTrue(configs)
        for path in configs:
            cfg = tomllib.loads(path.read_text("utf-8"))
            with self.subTest(config=path.name):
                self.assertEqual(sorted(cfg["data"]["languages"]), held)


if __name__ == "__main__":
    unittest.main()
