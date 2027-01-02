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
        supplement = common.stats().get("book_supplement")
        variants = {
            "s-books-prose": (0, 0, ""),
            "s-books-chatq": (0, .25, "-chatq0.25"),
        }
        for path in common.config_files():
            with self.subTest(path=path):
                cfg = tomllib.loads(path.read_text(encoding="utf-8"))
                widths.add(cfg["model"]["hidden_size"])
                row = {"config": path.relative_to(common.REPO).as_posix()}
                default, = config.expand([row])
                books = common.book_config(cfg)
                self.assertTrue(books["enabled"] and books["fixed_rows"])
                questions, chat, suffix = variants.get(path.stem, (.5, 0, "-q0.5"))
                self.assertEqual((books["share"], books["question_share"], books["chat_questions"]),
                                 (.05, questions, chat))
                capped = bool(cfg["train"].get("steps") or cfg["train"].get("plateau"))
                coverage = "" if capped else "-full1"
                longest = common.longest_row(cfg)                    # long book rows, as in the release sizes
                long = f"-long{longest}" if longest != common.context_of(cfg) else ""
                long += "-longrec" if books.get("records") else ""    # the corpus's long records too
                self.assertIn(f"-mixed{coverage}{suffix}{long}-inplace0.5", default["name"])
                self.assertEqual(books.get("supplement"), supplement)
                with patch.object(common, "stats", return_value={"version": "0.28.0"}):
                    self.assertEqual(common.book_config(cfg), {k: v for k, v in books.items() if k != "supplement"})
                    self.assertEqual(common.run_name(cfg), default["name"])
                bare, = config.expand([dict(row, no_books=True, instruction_rate=0, no_contrast=True)])
                bare_cmd, _ = agent.command_of(bare, {"save_minutes": 5})
                self.assertEqual(bare["name"], cfg["name"] + "-vg9")       # the decoder and its version
                self.assertEqual(bare_cmd[bare_cmd.index("--instruction-rate") + 1], "0")
                self.assertIn("--no-contrast", bare_cmd)
                self.assertNotIn("--no-contrast", agent.command_of(default, {"save_minutes": 5})[0])
                ordinary = path.stem not in ("l-families", "l-dialogue")
                self.assertEqual(common.standard_contrast(cfg), ordinary)
                if ordinary:
                    self.assertIn("-families-", default["name"])
                control, = config.expand([dict(row, no_books=True)])
                self.assertNotEqual(control["name"], default["name"])
                self.assertIn("--no-books", agent.command_of(control, {"save_minutes": 5})[0])
                self.assertNotIn("--no-books", agent.command_of(default, {"save_minutes": 5})[0])
                self.assertEqual(cfg["model"]["arch"], "value_gated")
                self.assertEqual(common.backend(cfg["model"]), "packed")
                vg21, = config.expand([dict(row, legacy_vg21=True)])
                self.assertEqual(vg21["name"], default["name"].replace("-vg9", "-vg2.1"))
                self.assertIn("--legacy-vg2.1", agent.command_of(vg21, {"save_minutes": 5})[0])
                for flag in ("legacy_qwen3", "legacy_vg2"):
                    with self.assertRaises(ValueError):
                        config.expand([dict(row, legacy_vg21=True, **{flag: True})])
                vg81, = config.expand([dict(row, legacy_vg81=True)])
                self.assertEqual(vg81["name"], default["name"].replace("-vg9", "-vg8.1"))
                self.assertIn("--legacy-vg8.1", agent.command_of(vg81, {"save_minutes": 5})[0])
                with self.assertRaises(ValueError):
                    config.expand([dict(row, legacy_vg81=True, legacy_vg8=True)])
                with self.assertRaises(ValueError):
                    config.expand([dict(row, legacy_vg81="false")])
                vg8, = config.expand([dict(row, legacy_vg8=True)])
                self.assertEqual(vg8["name"], default["name"].replace("-vg9", "-vg8"))
                self.assertIn("--legacy-vg8", agent.command_of(vg8, {"save_minutes": 5})[0])
                with self.assertRaises(ValueError):
                    config.expand([dict(row, legacy_vg8=True, legacy_vg7=True)])
                with self.assertRaises(ValueError):
                    config.expand([dict(row, legacy_vg8="false")])
                vg7, = config.expand([dict(row, legacy_vg7=True)])
                self.assertEqual(vg7["name"], default["name"].replace("-vg9", "-vg7"))
                self.assertIn("--legacy-vg7", agent.command_of(vg7, {"save_minutes": 5})[0])
                with self.assertRaises(ValueError):
                    config.expand([dict(row, legacy_vg7=True, legacy_vg61=True)])
                with self.assertRaises(ValueError):
                    config.expand([dict(row, legacy_vg7="false")])
                vg61, = config.expand([dict(row, legacy_vg61=True)])
                self.assertEqual(vg61["name"], default["name"].replace("-vg9", "-vg6.1"))
                self.assertIn("--legacy-vg6.1", agent.command_of(vg61, {"save_minutes": 5})[0])
                with self.assertRaises(ValueError):
                    config.expand([dict(row, legacy_vg61=True, legacy_vg6=True)])
                with self.assertRaises(ValueError):
                    config.expand([dict(row, legacy_vg61="false")])
                vg6, = config.expand([dict(row, legacy_vg6=True)])
                self.assertEqual(vg6["name"], default["name"].replace("-vg9", "-vg6"))
                self.assertIn("--legacy-vg6", agent.command_of(vg6, {"save_minutes": 5})[0])
                with self.assertRaises(ValueError):
                    config.expand([dict(row, legacy_vg6=True, legacy_vg51=True)])
                vg51, = config.expand([dict(row, legacy_vg51=True)])
                self.assertEqual(vg51["name"], default["name"].replace("-vg9", "-vg5.1"))
                self.assertIn("--legacy-vg5.1", agent.command_of(vg51, {"save_minutes": 5})[0])
                with self.assertRaises(ValueError):
                    config.expand([dict(row, legacy_vg51=True, legacy_vg5=True)])
                vg5, = config.expand([dict(row, legacy_vg5=True)])
                self.assertEqual(vg5["name"], default["name"].replace("-vg9", "-vg5"))
                self.assertIn("--legacy-vg5", agent.command_of(vg5, {"save_minutes": 5})[0])
                with self.assertRaises(ValueError):
                    config.expand([dict(row, legacy_vg5=True, legacy_vg41=True)])
                vg41, = config.expand([dict(row, legacy_vg41=True)])
                self.assertEqual(vg41["name"], default["name"].replace("-vg9", "-vg4.1"))
                self.assertIn("--legacy-vg4.1", agent.command_of(vg41, {"save_minutes": 5})[0])
                with self.assertRaises(ValueError):
                    config.expand([dict(row, legacy_vg4=True, legacy_vg41=True)])
                vg4, = config.expand([dict(row, legacy_vg4=True)])
                self.assertEqual(vg4["name"], default["name"].replace("-vg9", "-vg4"))
                self.assertIn("--legacy-vg4", agent.command_of(vg4, {"save_minutes": 5})[0])
                for flag in ("legacy_qwen3", "legacy_vg2", "legacy_vg21", "legacy_vg3", "legacy_vg31"):
                    with self.assertRaises(ValueError):
                        config.expand([dict(row, legacy_vg4=True, **{flag: True})])
                vg31, = config.expand([dict(row, legacy_vg31=True)])
                self.assertEqual(vg31["name"], default["name"].replace("-vg9", "-vg3.1"))
                self.assertIn("--legacy-vg3.1", agent.command_of(vg31, {"save_minutes": 5})[0])
                for flag in ("legacy_qwen3", "legacy_vg2", "legacy_vg21", "legacy_vg3"):
                    with self.assertRaises(ValueError):
                        config.expand([dict(row, legacy_vg31=True, **{flag: True})])
                vg3, = config.expand([dict(row, legacy_vg3=True)])
                self.assertEqual(vg3["name"], default["name"].replace("-vg9", "-vg3"))
                self.assertIn("--legacy-vg3", agent.command_of(vg3, {"save_minutes": 5})[0])
                for flag in ("legacy_qwen3", "legacy_vg2", "legacy_vg21"):
                    with self.assertRaises(ValueError):
                        config.expand([dict(row, legacy_vg3=True, **{flag: True})])
                vg2, = config.expand([dict(row, legacy_vg2=True)])
                self.assertEqual(vg2["name"], default["name"].replace("-vg9", "-vg2"))
                self.assertIn("--legacy-vg2", agent.command_of(vg2, {"save_minutes": 5})[0])
                with self.assertRaises(ValueError):
                    config.expand([dict(row, legacy_qwen3=True, legacy_vg2=True)])
                legacy, = config.expand([dict(row, legacy_qwen3=True)])
                self.assertEqual(legacy["name"], default["name"].replace("-vg9", "-qwen3v1"))
                self.assertNotIn("--legacy-qwen3", agent.command_of(default, {"save_minutes": 5})[0])
                self.assertIn("--legacy-qwen3", agent.command_of(legacy, {"save_minutes": 5})[0])
                self.assertEqual(common.run_name(cfg), default["name"])
                native, packed = config.expand([dict(row, backend="native"), dict(row, backend="packed")])
                self.assertEqual(default["name"], native["name"])
                self.assertEqual(native["name"].replace("-vg9", "-packed-vg9"), packed["name"])
                cfg["model"]["backend"] = "packed"
                self.assertEqual(common.run_name(cfg), packed["name"])
                cmd, _ = agent.command_of(packed, {"save_minutes": 5})
                self.assertEqual(cmd[cmd.index("--backend") + 1], "packed")
                self.assertIn("--resume", cmd)
        self.assertTrue({64, 96, 128, 192, 256, 384, 512} <= widths)

    def test_book_passes_in_launch_and_resume(self):
        row = dict(config="training/configs/experiments/book_pass/s-books-prose.toml")
        default, control = config.expand([row, dict(row, book_min_passes=0)])
        self.assertEqual(default["name"], control["name"].replace("-mixed", "-mixed-full1"))
        self.assertNotIn("--book-min-passes", agent.command_of(default, {"save_minutes": 5})[0])
        for n in (0, 1, 2):
            run, = config.expand([dict(row, book_min_passes=n)])
            cmd, _ = agent.command_of(run, {"save_minutes": 5})
            self.assertEqual(cmd[cmd.index("--book-min-passes") + 1], str(n))
            self.assertEqual(run["name"], control["name"].replace("-mixed", f"-mixed-full{n}") if n
                             else control["name"])
        smoke, full_smoke = config.expand([dict(row, smoke=True), dict(row, smoke=True, book_min_passes=1)])
        self.assertEqual(smoke["name"], control["name"])
        self.assertEqual(full_smoke["name"], default["name"])
        runs = config.load(common.HERE / "cloud-books-full.yml")["runs"]
        self.assertEqual(sorted(r["seed"] for r in runs), [0, 0, 1, 1, 2, 2])
        for r in runs:
            self.assertEqual("-mixed-full1-" in r["name"], r["book_min_passes"] == 1)
        self.assertEqual(sorted(r["book_min_passes"] for r in runs), [0, 0, 0, 1, 1, 1])

    def test_layout_default_and_validation(self):
        with self.assertRaisesRegex(ValueError, "legacy_qwen3"):
            config.expand([{"config": "training/configs/s.toml", "legacy_qwen3": "false"}])
        self.assertEqual(common.backend({}), "packed")
        self.assertEqual(common.backend({}, historical=True), "native")
        for value in (None, False, "Packed", "fast"):
            with self.assertRaisesRegex(ValueError, "backend"):
                config.expand([{"config": "training/configs/s.toml", "backend": value}])

    def test_new_build_and_historical_chat(self):
        from training.model import build, prepare
        from training.packed import PackedForCausalLM, unpack
        from training.value_gated import ValueGatedForCausalLM
        path = common.HERE / "configs/4xs.toml"
        cfg = tomllib.loads(path.read_text(encoding="utf-8"))
        self.assertIsInstance(build(cfg, 97, 0, 7), ValueGatedForCausalLM)
        cfg["model"]["arch"] = "qwen3"
        net = build(cfg, 97, 0, 7)
        self.assertIsInstance(net, PackedForCausalLM)
        native = unpack(net)
        self.assertIs(prepare(native, cfg["model"], from_export=True), native)
        m = dict(cfg["model"], backend="packed")
        self.assertIsInstance(prepare(native, m, from_export=True), PackedForCausalLM)

    def test_resume_inherits_the_saved_layout(self):
        path = common.HERE / "configs/4xs.toml"
        for arch, layout in ((None, None), ("qwen3", "native"), ("qwen3", "packed"), ("value_gated", "packed")):
            with self.subTest(arch=arch, layout=layout), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run = root / "date_4xs_dtest_s0"
                run.mkdir()
                old = tomllib.loads(path.read_text(encoding="utf-8"))
                if arch is None:
                    old["model"].pop("arch")
                else:
                    old["model"]["arch"] = arch
                    old["model"]["arch_version"] = common.arch_version(arch)
                if layout:
                    old["model"]["backend"] = layout
                common.write_json(run / "run.json", {"status": "running", "config": old})
                (run / "last.pt").touch()
                cfg = tomllib.loads(path.read_text(encoding="utf-8"))
                with (patch("sys.argv", ["train", str(path), "--resume", "--cpu", "--no-books", "--no-contrast",
                                         "--instruction-rate", "0"]),
                      patch.object(train, "RUNS", root), patch.object(train, "CHECKPOINTS", root),
                      patch.object(train.tomllib, "loads", return_value=cfg),
                      patch.object(common, "dataset", return_value={"version": "test"}),
                      patch.object(train.tokenizer, "for_config", return_value="test"),
                      patch.object(train.tokenizer, "load"),
                      patch.object(train.torch, "load", side_effect=RuntimeError("checked layout"))):
                    with self.assertRaisesRegex(RuntimeError, "checked layout"):
                        train.main()
                self.assertEqual(cfg["model"]["backend"], layout or "native")
                self.assertEqual(cfg["model"]["arch"], arch or "qwen3")

    def test_resume_rejects_wrong_layout_before_loading(self):
        path = common.HERE / "configs/4xs.toml"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "date_4xs-packed_dtest_s0"
            run.mkdir()
            old = tomllib.loads(path.read_text(encoding="utf-8"))
            old["model"]["arch"] = "qwen3"
            old["model"].pop("backend", None)
            common.write_json(run / "run.json", {"status": "running", "config": old})
            (run / "last.pt").touch()
            with (patch("sys.argv", ["train", str(path), "--resume", "--cpu", "--no-books", "--no-contrast",
                                     "--instruction-rate", "0", "--backend", "packed"]),
                  patch.object(train, "RUNS", root), patch.object(train, "CHECKPOINTS", root),
                  patch.object(common, "dataset", return_value={"version": "test"}),
                  patch.object(train.tokenizer, "for_config", return_value="test"),
                  patch.object(train.tokenizer, "load")):
                with self.assertRaisesRegex(SystemExit, "model.backend changed"):
                    train.main()


if __name__ == "__main__":
    unittest.main()
