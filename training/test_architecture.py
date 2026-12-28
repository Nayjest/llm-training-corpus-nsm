"""Cross-check command selection, initialization, exports, chat tuning and resume on CPU."""

from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import torch

from training import common, model, train
from training.cloud import agent, config


SHAPES = ("4xs", "3xs", "2xs", "xs", "s-c-e10", "m-c-e10", "l-c-e10")
NEW = common.ARCHITECTURES[1:]


def path(size):
    return common.HERE / f"configs/qwen3-{size}.toml"


def recipe(size, arch):
    cfg = tomllib.loads(path(size).read_text(encoding="utf-8"))
    cfg["model"]["arch"] = arch
    return cfg


class ArchitectureTests(unittest.TestCase):
    @torch.no_grad()
    def test_sizes_and_cloud(self):
        for size in SHAPES:
            source = path(size).relative_to(common.REPO).as_posix()
            jobs = config.expand([dict(config=source, arch=arch) for arch in common.ARCHITECTURES])
            limit = model.sizes(model.build(recipe(size, "qwen3"), 127, 0, 0))["total"]
            for job in jobs:
                arch = job["arch"]
                with self.subTest(size=size, arch=arch):
                    cfg = recipe(size, arch)
                    self.assertEqual(common.run_name(cfg), f"{arch}-{size}")
                    self.assertEqual(job["name"], common.run_name(cfg))
                    command, _ = agent.command_of(job, {"save_minutes": 5})
                    self.assertEqual(command[command.index("--arch") + 1], arch)
                    net = model.build(cfg, 127, 0, 0).eval()
                    self.assertLessEqual(model.sizes(net)["total"], limit)
                    self.assertIs(net.model.embed_tokens.weight, net.lm_head.weight)
                    self.assertTrue(torch.isfinite(net(torch.tensor([[0, 6, 8]])).logits).all())
                    del net

    @torch.no_grad()
    def test_export_and_chat_load(self):
        ids = torch.tensor([[0, 3, 5, 6, 9]])
        with tempfile.TemporaryDirectory() as tmp:
            for arch in common.ARCHITECTURES:
                m = recipe("4xs", arch)["model"]
                net = model.build({"model": m}, 127, 0, 0).eval()
                net.model.norm.weight.fill_(.75)
                model.export(net, Path(tmp) / arch)
                for restored in (model.load_export(tmp, subfolder=arch), model.load_export(Path(tmp) / arch)):
                    out = model.prepare(restored, m, from_export=True)
                    torch.testing.assert_close(net(ids).logits, out(ids).logits, rtol=0, atol=0)
                    other = "qwen3" if arch != "qwen3" else NEW[0]
                    with self.assertRaisesRegex(ValueError, "weights"):
                        model.prepare(restored, {"arch": other}, from_export=True)
            common.write_json(Path(tmp) / "config.json", {"model_type": "unknown"})
            with self.assertRaisesRegex(ValueError, "Unknown checkpoint"):
                model.load_export(tmp)

    def test_invalid_settings(self):
        with self.assertRaisesRegex(ValueError, "model.arch"):
            common.run_name(dict(name="tiny", model={"arch": "typo"}))
        for arch in NEW:
            self.assertEqual(common.run_name(dict(name="tiny", model={"arch": arch})), "tiny-" + arch)
            for key, value in (("backend", "packed"), ("logit_scale", 4)):
                with self.assertRaisesRegex(ValueError, key):
                    common.run_name(dict(name="qwen3-s", model={"arch": arch, key: value}))

    def test_resume_rejects_mismatched_architecture(self):
        for arch in NEW:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run = root / f"date_{arch}-4xs_dtest_s0"
                old = recipe("4xs", "qwen3")
                common.write_json(run / "run.json", {"status": "running", "config": old})
                (run / "last.pt").touch()
                with (patch("sys.argv", ["train", str(path("4xs")), "--resume", "--cpu", "--arch", arch]),
                      patch.object(train, "RUNS", root), patch.object(train, "CHECKPOINTS", root),
                      patch.object(common, "dataset", return_value={"version": "test"}),
                      patch.object(train.tokenizer, "for_config", return_value="test"),
                      patch.object(train.tokenizer, "load")):
                    with self.assertRaisesRegex(SystemExit, "model.arch changed"):
                        train.main()


if __name__ == "__main__":
    unittest.main()
