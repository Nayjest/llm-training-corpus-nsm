"""Check every training recipe in light CI without torch or the full datasets."""

import tomllib
import unittest

from training import common
from training.cloud import config


class BookDefaults(unittest.TestCase):
    def test_every_recipe_covers_its_training_passages(self):
        paths = sorted((common.HERE / "configs").glob("*.toml"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(config=path.name):
                cfg = tomllib.loads(path.read_text(encoding="utf-8"))
                books = common.book_config(cfg)
                self.assertTrue(books["enabled"])
                self.assertEqual(books["schedule"], "mixed")
                capped = bool(cfg["train"].get("steps") or cfg["train"].get("plateau"))
                if capped:
                    self.assertEqual(cfg["books"]["min_passes"], 0)
                self.assertEqual(common.book_min_passes(books), 0 if capped else 1)
                row = {"config": path.relative_to(common.REPO).as_posix()}
                default, = config.expand([row])
                control, = config.expand([dict(row, book_min_passes=0)])
                self.assertEqual(default["name"], common.run_name(cfg))
                self.assertEqual("-mixed-full1-" in default["name"], not capped)
                self.assertNotIn("-full", control["name"])

    def test_new_and_historical_book_defaults(self):
        default = common.book_config({})
        self.assertEqual(default["min_passes"], 1)
        self.assertEqual(default, common.book_config({"books": {"min_passes": 1}}))
        self.assertEqual(common.book_config({}, smoke=True)["min_passes"], 0)
        control = common.book_config({"books": {"min_passes": 0}})
        old = {k: v for k, v in control.items() if k != "min_passes"}
        self.assertEqual(common.book_min_passes(old), 0)
        self.assertEqual(common.config_changes({"books": old}, {"books": control}), [])
        self.assertEqual(common.config_changes({"books": old}, {"books": default}), ["books.min_passes"])
        for train in ({"steps": 10}, {"plateau": {"max_steps": 10}}):
            with self.assertRaisesRegex(ValueError, "min_passes = 0"):
                common.book_config({"train": train})
            self.assertEqual(common.book_config({"train": train, "books": {"min_passes": 0}}), control)

    def test_explicit_passes_have_their_own_run_name(self):
        cfg = {"name": "reader", "books": {"min_passes": 1}}
        self.assertIn("-mixed-full1-q0.5-", common.run_name(cfg))
        for value in (True, -1, 3, 1.5, "1"):
            with self.assertRaisesRegex(ValueError, "min_passes"):
                common.book_config({"books": {"min_passes": value}})
        with self.assertRaisesRegex(ValueError, "mixed"):
            common.book_config({"books": {"min_passes": 1, "schedule": "staged"}})
        for train in ({"steps": 10}, {"plateau": {"max_steps": 10}}):
            with self.assertRaisesRegex(ValueError, "whole epochs"):
                common.book_config(dict(cfg, train=train))
        self.assertNotIn("-full", common.run_name({"name": "reader", "books": {"min_passes": 0}}))

if __name__ == "__main__":
    unittest.main()
