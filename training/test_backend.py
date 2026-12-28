"""The local trainer and the cloud launcher must select the same backend and run."""

import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from training import common, train
from training.cloud import agent, config


class BackendTests(unittest.TestCase):
    def test_existing_recipes_and_cloud_commands(self):
        widths = set()
        for path in (common.HERE / "configs").glob("qwen3-*.toml"):
            with self.subTest(path=path):
                cfg = tomllib.loads(path.read_text(encoding="utf-8"))
                widths.add(cfg["model"]["hidden_size"])
                row = {"config": path.relative_to(common.REPO).as_posix()}
                native, packed = config.expand([dict(row, backend="native"), dict(row, backend="packed")])
                self.assertEqual(native["name"] + "-packed", packed["name"])
                cfg["model"]["backend"] = "packed"
                self.assertEqual(common.run_name(cfg), packed["name"])
                cmd, _ = agent.command_of(packed, {"save_minutes": 5})
                self.assertEqual(cmd[cmd.index("--backend") + 1], "packed")
                self.assertIn("--resume", cmd)
        self.assertTrue({64, 96, 128, 192, 256, 384, 512} <= widths)

    def test_layout_default_and_validation(self):
        self.assertEqual(common.backend({}), "native")
        for value in (None, False, "Packed", "fast"):
            with self.assertRaisesRegex(ValueError, "backend"):
                config.expand([{"config": "training/configs/qwen3-s.toml", "backend": value}])

    def test_resume_rejects_wrong_layout_before_loading(self):
        path = common.HERE / "configs/qwen3-4xs.toml"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "date_qwen3-4xs-packed_dtest_s0"
            run.mkdir()
            old = tomllib.loads(path.read_text(encoding="utf-8"))
            old["model"].pop("backend", None)
            common.write_json(run / "run.json", {"status": "running", "config": old})
            (run / "last.pt").touch()
            with (patch("sys.argv", ["train", str(path), "--resume", "--cpu", "--backend", "packed"]),
                  patch.object(train, "RUNS", root), patch.object(train, "CHECKPOINTS", root),
                  patch.object(common, "dataset", return_value={"version": "test"}),
                  patch.object(train.tokenizer, "for_config", return_value="test"),
                  patch.object(train.tokenizer, "load")):
                with self.assertRaisesRegex(SystemExit, "model.backend changed"):
                    train.main()


if __name__ == "__main__":
    unittest.main()
