"""Two runs never share a run id's folders: python -m unittest training.test_run_ids

On 2026-12-28 a launch trained `qwen3-l-c-e10` with the new default decoder
(Value + Gated Attention) under the id F43's Qwen3 runs of the same recipe had
earlier that day, and its files were copied into theirs (training/README.md#run-ids).
The launcher's side is tested in training.cloud.test_cloud (RunIds).
"""

import json
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from training import common, train

CONFIG = common.HERE / "configs/4xs.toml"
FLAGS = ["--cpu", "--no-books", "--instruction-rate", "0", "--no-contrast"]


def info(started: str = "2026-12-28T16:50:24", arch: str = "qwen3", status: str = "done",
         version: int | str | None = None, **config) -> dict:
    """A run.json as training.train writes it, of `4xs` with `arch`: of `version`, or
    of before decoder versions."""
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    cfg["model"]["arch"] = arch
    if version is not None:
        cfg["model"]["arch_version"] = version
    cfg.update(config)
    return {"id": "x", "status": status, "started": started, "config": cfg,
            "config_file": "training/configs/4xs.toml"}


class Names(unittest.TestCase):
    def test_the_name_ends_with_the_decoder_and_its_version_then_the_tag(self):
        cfg = {"name": "qwen3-l-c-e10", "model": {"arch": "value_gated"}, "books": {"enabled": False},
               "chat": {"instruction_rate": 0.5}}
        self.assertEqual(common.run_name(cfg), "qwen3-l-c-e10-inplace0.5-vg9")
        self.assertEqual(common.run_name(cfg, legacy_vg81=True), "qwen3-l-c-e10-inplace0.5-vg8.1")
        self.assertEqual(common.run_name(cfg, legacy_vg8=True), "qwen3-l-c-e10-inplace0.5-vg8")
        self.assertEqual(common.run_name(cfg, legacy_vg7=True), "qwen3-l-c-e10-inplace0.5-vg7")
        self.assertEqual(common.run_name(cfg, legacy_vg61=True), "qwen3-l-c-e10-inplace0.5-vg6.1")
        self.assertEqual(common.run_name(cfg, legacy_vg6=True), "qwen3-l-c-e10-inplace0.5-vg6")
        self.assertEqual(common.run_name(cfg, legacy_vg51=True), "qwen3-l-c-e10-inplace0.5-vg5.1")
        self.assertEqual(common.run_name(cfg, legacy_vg5=True), "qwen3-l-c-e10-inplace0.5-vg5")
        self.assertEqual(common.run_name(cfg, legacy_vg41=True), "qwen3-l-c-e10-inplace0.5-vg4.1")
        self.assertEqual(common.run_name(cfg, legacy_vg4=True), "qwen3-l-c-e10-inplace0.5-vg4")
        self.assertEqual(common.run_name(cfg, legacy_vg31=True), "qwen3-l-c-e10-inplace0.5-vg3.1")
        self.assertEqual(common.run_name(cfg, legacy_vg3=True), "qwen3-l-c-e10-inplace0.5-vg3")
        self.assertEqual(common.run_name(cfg, legacy_vg21=True), "qwen3-l-c-e10-inplace0.5-vg2.1")
        self.assertEqual(common.run_name(cfg, legacy_qwen3=True), "qwen3-l-c-e10-inplace0.5-qwen3v1")
        self.assertEqual(common.run_name({**cfg, "model": {"arch": "qwen3"}}), "qwen3-l-c-e10-inplace0.5-qwen3v1")
        self.assertEqual(common.run_name({**cfg, "tag": "x"}), "qwen3-l-c-e10-inplace0.5-vg9-x")
        for two in ({"legacy_vg3": True, "legacy_vg21": True}, {"legacy_vg3": True, "legacy_vg2": True}):
            with self.subTest(flags=two), self.assertRaisesRegex(ValueError, "no other legacy flag"):
                common.run_name(cfg, **two)
        with self.assertRaisesRegex(ValueError, "--legacy-vg3 requires Value"):
            common.run_name({**cfg, "model": {"arch": "qwen3"}}, legacy_vg3=True)
        # the names of before, which --resume still finds: F43 and F44 both had the first
        self.assertEqual(common.run_name(cfg, versioned=False), "qwen3-l-c-e10-inplace0.5")
        self.assertEqual(common.run_name(cfg, legacy_qwen3=True, versioned=False),
                         "qwen3-l-c-e10-inplace0.5-legacy-qwen3")
        with self.assertRaisesRegex(ValueError, "unknown model.arch"):
            common.run_name({**cfg, "model": {"arch": "mamba"}})
        for bad in ("", "a_b", "-x", "a b", 3):
            with self.subTest(tag=bad), self.assertRaises(ValueError):
                common.run_name({**cfg, "tag": bad})

    def test_a_mark_reads_apart_from_its_version(self):
        marks = [mark for mark, _ in common.DECODERS.values()]
        self.assertEqual(len(set(marks)), len(marks))
        for mark, version in common.DECODERS.values():
            self.assertTrue(common.TAG.fullmatch(mark) and mark[-1].isalpha(), mark)
            self.assertRegex(str(version), r"^[1-9]\d*(?:\.\d+)?$")

    def test_the_id_is_the_date_the_name_the_version_and_the_seed(self):
        self.assertEqual(common.run_id("qwen3-l-c-e10-instructions0.5", "0.25.0", 1, "2026-12-28"),
                         "2026-12-28_qwen3-l-c-e10-instructions0.5_d0.25.0_s1")


class Clash(unittest.TestCase):
    def test_what_tells_two_runs_of_one_id_apart(self):
        old = info()
        self.assertEqual(common.other_run(old, json.loads(json.dumps(old))), [])     # copied again
        self.assertEqual(common.other_run(old, {**old, "status": "running", "resumed": [{}]}), [])
        new = info("2026-12-28T18:34:10", "value_gated")
        found = common.other_run(old, new)
        self.assertEqual(len(found), 3)
        self.assertIn("decoder qwen3 v1, this one value_gated v1", found)
        self.assertIn("model.arch", found[2])
        self.assertTrue(common.other_run(old, info(chat={"instruction_rate": 0.0}))[0].startswith("config"))
        # a run of before decoder versions has version 1 of its decoder
        self.assertEqual(common.decoder(info()), ("qwen3", 1))
        self.assertEqual(common.other_run(info(arch="value_gated"), info(arch="value_gated", version=1))[1:], [])
        later = common.other_run(info(arch="value_gated", version=1), info(arch="value_gated", version=2))
        self.assertIn("decoder value_gated v1, this one value_gated v2", later)

    def test_a_run_may_write_only_into_empty_folders_or_its_own(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, ckpt, index = Path(tmp) / "runs" / "r", Path(tmp) / "checkpoints" / "r", Path(tmp) / "index.jsonl"
            self.assertEqual(common.clash(folder, ckpt, None, index), "")              # nothing there
            folder.mkdir(parents=True)
            self.assertEqual(common.clash(folder, ckpt, None, index), "")              # an empty folder
            common.append_jsonl(index, {"id": "r"})
            self.assertIn("lists a run", common.clash(folder, ckpt, None, index))       # a run whose folder is gone
            index.unlink()
            (ckpt / "final").mkdir(parents=True)
            self.assertIn("holds the weights of a run", common.clash(folder, ckpt))
            common.write_json(folder / "run.json", info())
            self.assertIn("holds a run (started 2026-12-28T16:50:24, qwen3", common.clash(folder, ckpt))
            self.assertEqual(common.clash(folder, ckpt, info(status="running")), "")    # this very run
            self.assertIn("holds another run", common.clash(folder, ckpt, info("2026-12-28T18:34:10", "value_gated")))

    def test_force_takes_the_runs_line_out_of_the_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = Path(tmp) / "index.jsonl"
            index.write_text('{"id": "a", "valid": 0.1}\n{"id": "b"}\n{"id": "a"}\n', encoding="utf-8")
            common.drop_rows(index, "a")
            self.assertEqual(index.read_text(encoding="utf-8"), '{"id": "b"}\n')
            common.drop_rows(Path(tmp) / "none.jsonl", "a")                            # no index: nothing to do


def resuming(path, **kw):
    raise RuntimeError(f"resuming {Path(path).parent.name}")


class Trainer(unittest.TestCase):
    """training.train up to the point where it would read the data: what it does with the folders."""

    def main(self, tmp: str, *args: str, config: Path = CONFIG, chosen=None) -> None:
        """`chosen`, if given, stands in for the tokenizer a config chooses (`tokenizer.for_config`)."""
        root, ckpt = Path(tmp) / "runs", Path(tmp) / "checkpoints"
        with (patch("sys.argv", ["train", str(config), *FLAGS, *args]),
              patch.object(train, "RUNS", root), patch.object(train, "CHECKPOINTS", ckpt),
              patch.object(common, "dataset", return_value={"version": "test"}),
              patch.object(train.tokenizer, "for_config", **({"side_effect": chosen} if chosen else
                                                              {"return_value": "test"})),
              patch.object(train.tokenizer, "load"),
              patch.object(train.data, "types", side_effect=RuntimeError("past the folders")),
              patch.object(train.torch, "load", side_effect=resuming)):
            train.main()

    def run_id(self, tag: str = "", versioned: bool = True, config: str = "4xs") -> str:
        name = common.run_name({"name": config, "model": {"arch": "value_gated"}, "books": {"enabled": False},
                                "chat": {"instruction_rate": 0}, **({"tag": tag} if tag else {})}, versioned=versioned)
        # as FLAGS make it
        return common.run_id(name, "test", 0)

    def test_a_folder_of_the_id_with_another_run_is_refused(self):
        """F44 before decoder versions: Value + Gated Attention under the id of F43's Qwen3 runs,
        here and on a machine (which always passes --resume: a finished run is not resumed)."""
        for extra in ((), ("--resume",)):
            with self.subTest(flags=extra), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp) / "runs" / self.run_id()
                common.write_json(folder / "run.json", info())
                with self.assertRaises(SystemExit) as caught:
                    self.main(tmp, *extra)
                said = str(caught.exception)
                self.assertIn("holds a run (started 2026-12-28T16:50:24, qwen3", said)
                self.assertIn("--tag <word>", said)
                self.assertIn("_4xs-vg9-<word>_dtest_s0", said)
                self.assertEqual(json.loads((folder / "run.json").read_text(encoding="utf-8"))["started"],
                                 "2026-12-28T16:50:24")             # untouched

    def test_weights_without_their_run_folder_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "checkpoints" / self.run_id() / "final").mkdir(parents=True)
            with self.assertRaisesRegex(SystemExit, "holds the weights of a run"):
                self.main(tmp)

    def test_a_run_listed_in_the_index_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            common.append_jsonl(Path(tmp) / "runs" / "index.jsonl", {"id": self.run_id()})
            with self.assertRaisesRegex(SystemExit, "lists a run of this id"):
                self.main(tmp)

    def test_a_tag_gives_the_run_an_id_of_its_own(self):
        with tempfile.TemporaryDirectory() as tmp:
            common.write_json(Path(tmp) / "runs" / self.run_id() / "run.json", info())
            with self.assertRaisesRegex(RuntimeError, "past the folders"):
                self.main(tmp, "--tag", "vg")
            self.assertTrue((Path(tmp) / "runs" / self.run_id("vg")).is_dir())
            with self.assertRaises(SystemExit):
                self.main(tmp, "--tag", "v_g")                     # `_` would split the id

    def test_force_replaces_the_run_and_its_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "runs" / self.run_id()
            common.write_json(folder / "run.json", info())
            (Path(tmp) / "checkpoints" / self.run_id() / "final").mkdir(parents=True)
            common.append_jsonl(Path(tmp) / "runs" / "index.jsonl", {"id": self.run_id()})
            common.append_jsonl(Path(tmp) / "runs" / "index.jsonl", {"id": "other"})
            with self.assertRaisesRegex(RuntimeError, "past the folders"):
                self.main(tmp, "--force")
            self.assertFalse((folder / "run.json").exists())
            self.assertFalse((Path(tmp) / "checkpoints" / self.run_id() / "final").exists())
            self.assertEqual(common.read_jsonl(Path(tmp) / "runs" / "index.jsonl"), [{"id": "other"}])

    def test_resume_of_the_same_run_goes_on(self):
        """An unfinished run with its last.pt is resumed, with its own decoder, whatever the default."""
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "runs" / self.run_id()
            common.write_json(folder / "run.json", info(arch="value_gated", status="running",
                                                        version=common.arch_version("value_gated")))
            (Path(tmp) / "checkpoints" / self.run_id()).mkdir(parents=True)
            (Path(tmp) / "checkpoints" / self.run_id() / "last.pt").touch()
            with self.assertRaisesRegex(RuntimeError, "resuming"):
                self.main(tmp, "--resume")

    def unfinished(self, tmp: str, run_id: str, **run) -> Path:
        folder = Path(tmp) / "runs" / run_id
        common.write_json(folder / "run.json", info(status="running", **run))
        (Path(tmp) / "checkpoints" / run_id).mkdir(parents=True)
        (Path(tmp) / "checkpoints" / run_id / "last.pt").touch()
        return folder

    def test_runs_of_two_decoders_get_ids_of_their_own(self):
        """F43 and F44 again: the Qwen3 run is at home under the name of before decoder versions,
        and the Value + Gated run of the same recipe, the same day, has an id of its own."""
        with tempfile.TemporaryDirectory() as tmp:
            common.write_json(Path(tmp) / "runs" / self.run_id(versioned=False) / "run.json", info())
            with self.assertRaisesRegex(RuntimeError, "past the folders"):
                self.main(tmp, "--resume")
            self.assertTrue(self.run_id().endswith("_4xs-vg9_dtest_s0"))
            self.assertTrue((Path(tmp) / "runs" / self.run_id()).is_dir())

    def test_an_unversioned_qwen3_run_keeps_its_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = self.unfinished(tmp, self.run_id(versioned=False), arch="qwen3")
            cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
            with patch.object(train.tomllib, "loads", return_value=cfg), self.assertRaisesRegex(
                    RuntimeError, f"resuming {folder.name}$"):
                self.main(tmp, "--resume")
            self.assertEqual((cfg["model"]["arch"], cfg["model"]["arch_version"]), ("qwen3", 1))
            self.assertEqual(cfg["name"], "4xs")
            self.assertFalse((Path(tmp) / "runs" / self.run_id()).exists())

    def test_a_run_begun_under_its_configs_old_name_is_resumed(self):
        """4xs was qwen3-4xs until 2026-12-31 (training/configs/renamed.tsv): --resume goes on with a
        run begun under the old name, versioned or from before decoder versions, and keeps the name."""
        for versioned, arch, version in ((True, "value_gated", common.arch_version("value_gated")),
                                         (False, "qwen3", None)):
            old = self.run_id(versioned=versioned, config="qwen3-4xs")
            with self.subTest(run=old), tempfile.TemporaryDirectory() as tmp:
                name = old.split("_")[1]
                folder = self.unfinished(tmp, old, arch=arch, version=version, name=name)
                cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
                with patch.object(train.tomllib, "loads", return_value=cfg), self.assertRaisesRegex(
                        RuntimeError, f"resuming {folder.name}$"):
                    self.main(tmp, "--resume")
                self.assertEqual(cfg["name"], name)
                self.assertFalse((Path(tmp) / "runs" / self.run_id()).exists())

    def test_an_old_config_path_trains_the_config_under_its_new_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "past the folders"):
                self.main(tmp, config=common.HERE / "configs/qwen3-4xs.toml")
            self.assertTrue((Path(tmp) / "runs" / self.run_id()).is_dir())
            self.assertTrue(self.run_id().endswith(f"_4xs-vg{common.arch_version('value_gated')}_dtest_s0"))

    def test_unversioned_value_gated_cannot_resume_as_geglu(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = self.unfinished(tmp, self.run_id(versioned=False), arch="value_gated")
            with self.assertRaisesRegex(SystemExit, "trains value_gated v1, and this code has v9"):
                self.main(tmp, "--resume")
            self.assertFalse((Path(tmp) / "runs" / self.run_id()).exists())
            self.assertTrue(self.run_id().endswith("-vg9_dtest_s0"))
            self.assertTrue((folder / "run.json").exists())

    def test_vg21_resumes_only_with_compatibility_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = self.run_id().replace("-vg9_", "-vg2.1_")
            self.unfinished(tmp, old, arch="value_gated", version="2.1")
            with self.assertRaisesRegex(RuntimeError, "past the folders"):
                self.main(tmp, "--resume")
            with self.assertRaisesRegex(RuntimeError, f"resuming {old}$"):
                self.main(tmp, "--legacy-vg2.1", "--resume")

    def test_vg2_resumes_only_with_compatibility_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = self.run_id().replace("-vg9_", "-vg2_")
            self.unfinished(tmp, old, arch="value_gated", version=2)
            with self.assertRaisesRegex(RuntimeError, "past the folders"):
                self.main(tmp, "--resume")
            with self.assertRaisesRegex(RuntimeError, f"resuming {old}$"):
                self.main(tmp, "--legacy-vg2", "--resume")

    def test_vg81_resumes_only_with_compatibility_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = self.run_id().replace("-vg9_", "-vg8.1_")
            self.unfinished(tmp, old, arch="value_gated", version="8.1")
            with self.assertRaisesRegex(RuntimeError, "past the folders"):
                self.main(tmp, "--resume")
            with self.assertRaisesRegex(RuntimeError, f"resuming {old}$"):
                self.main(tmp, "--legacy-vg8.1", "--resume")

    def test_vg8_resumes_only_with_compatibility_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = self.run_id().replace("-vg9_", "-vg8_")
            self.unfinished(tmp, old, arch="value_gated", version=8)
            with self.assertRaisesRegex(RuntimeError, "past the folders"):
                self.main(tmp, "--resume")
            with self.assertRaisesRegex(RuntimeError, f"resuming {old}$"):
                self.main(tmp, "--legacy-vg8", "--resume")

    def test_vg7_resumes_only_with_compatibility_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = self.run_id().replace("-vg9_", "-vg7_")
            self.unfinished(tmp, old, arch="value_gated", version=7)
            with self.assertRaisesRegex(RuntimeError, "past the folders"):
                self.main(tmp, "--resume")
            with self.assertRaisesRegex(RuntimeError, f"resuming {old}$"):
                self.main(tmp, "--legacy-vg7", "--resume")

    def test_vg61_resumes_only_with_compatibility_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = self.run_id().replace("-vg9_", "-vg6.1_")
            self.unfinished(tmp, old, arch="value_gated", version="6.1")
            with self.assertRaisesRegex(RuntimeError, "past the folders"):
                self.main(tmp, "--resume")
            with self.assertRaisesRegex(RuntimeError, f"resuming {old}$"):
                self.main(tmp, "--legacy-vg6.1", "--resume")

    def test_vg6_resumes_only_with_compatibility_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = self.run_id().replace("-vg9_", "-vg6_")
            self.unfinished(tmp, old, arch="value_gated", version=6)
            with self.assertRaisesRegex(RuntimeError, "past the folders"):
                self.main(tmp, "--resume")
            self.assertTrue((Path(tmp) / "runs" / self.run_id()).is_dir())
            with self.assertRaisesRegex(RuntimeError, f"resuming {old}$"):
                self.main(tmp, "--legacy-vg6", "--resume")

    def test_vg51_resumes_only_with_compatibility_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = self.run_id().replace("-vg9_", "-vg5.1_")
            self.unfinished(tmp, old, arch="value_gated", version="5.1")
            with self.assertRaisesRegex(RuntimeError, "past the folders"):
                self.main(tmp, "--resume")
            self.assertTrue((Path(tmp) / "runs" / self.run_id()).is_dir())
            with self.assertRaisesRegex(RuntimeError, f"resuming {old}$"):
                self.main(tmp, "--legacy-vg5.1", "--resume")

    def test_vg5_resumes_only_with_compatibility_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = self.run_id().replace("-vg9_", "-vg5_")
            self.unfinished(tmp, old, arch="value_gated", version=5)
            with self.assertRaisesRegex(RuntimeError, "past the folders"):
                self.main(tmp, "--resume")
            self.assertTrue((Path(tmp) / "runs" / self.run_id()).is_dir())
            with self.assertRaisesRegex(RuntimeError, f"resuming {old}$"):
                self.main(tmp, "--legacy-vg5", "--resume")

    def test_vg41_resumes_only_with_compatibility_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = self.run_id().replace("-vg9_", "-vg4.1_")
            self.unfinished(tmp, old, arch="value_gated", version="4.1")
            with self.assertRaisesRegex(RuntimeError, "past the folders"):
                self.main(tmp, "--resume")
            self.assertTrue((Path(tmp) / "runs" / self.run_id()).is_dir())
            with self.assertRaisesRegex(RuntimeError, f"resuming {old}$"):
                self.main(tmp, "--legacy-vg4.1", "--resume")

    def test_vg4_resumes_only_with_compatibility_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = self.run_id().replace("-vg9_", "-vg4_")
            self.unfinished(tmp, old, arch="value_gated", version=4)
            with self.assertRaisesRegex(RuntimeError, "past the folders"):
                self.main(tmp, "--resume")
            self.assertTrue((Path(tmp) / "runs" / self.run_id()).is_dir())
            with self.assertRaisesRegex(RuntimeError, f"resuming {old}$"):
                self.main(tmp, "--legacy-vg4", "--resume")

    def test_vg31_resumes_only_with_compatibility_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = self.run_id().replace("-vg9_", "-vg3.1_")
            self.unfinished(tmp, old, arch="value_gated", version="3.1")
            with self.assertRaisesRegex(RuntimeError, "past the folders"):
                self.main(tmp, "--resume")
            self.assertTrue((Path(tmp) / "runs" / self.run_id()).is_dir())
            with self.assertRaisesRegex(RuntimeError, f"resuming {old}$"):
                self.main(tmp, "--legacy-vg3.1", "--resume")

    def test_vg3_resumes_only_with_compatibility_flag(self):
        """A vg3 run, begun before vg3.1, goes on under its own name only with --legacy-vg3; plain
        --resume starts a vg9 run beside it."""
        with tempfile.TemporaryDirectory() as tmp:
            old = self.run_id().replace("-vg9_", "-vg3_")
            self.unfinished(tmp, old, arch="value_gated", version=3)
            with self.assertRaisesRegex(RuntimeError, "past the folders"):
                self.main(tmp, "--resume")
            self.assertTrue((Path(tmp) / "runs" / self.run_id()).is_dir())
            with self.assertRaisesRegex(RuntimeError, f"resuming {old}$"):
                self.main(tmp, "--legacy-vg3", "--resume")

    def test_the_tokenizer_keeps_the_decisive_words_whole_from_vg31(self):
        """vg3.1 chooses the whole-word tokenizer, unless the config says `whole = false`; vg3,
        vg2.1 and vg2 keep the one they had, for a new run and for a resumed one."""
        asked = []

        def chosen(cfg, version):
            asked.append(common.whole_words(cfg))
            return "test"
        for flags, config, whole in (((), CONFIG, True), (("--legacy-vg8.1",), CONFIG, True),
                                       (("--legacy-vg8",), CONFIG, True),
                                       (("--legacy-vg7",), CONFIG, True),
                                       (("--legacy-vg6.1",), CONFIG, True),
                                       (("--legacy-vg6",), CONFIG, True),
                                       (("--legacy-vg5.1",), CONFIG, True),
                                       (("--legacy-vg5",), CONFIG, True),
                                       (("--legacy-vg4.1",), CONFIG, True),
                                       (("--legacy-vg4",), CONFIG, True),
                                     (("--legacy-vg3.1",), CONFIG, True),
                                     (("--legacy-vg3",), CONFIG, False),
                                     (("--legacy-vg2.1",), CONFIG, False), (("--legacy-vg2",), CONFIG, False),
                                     ((), "whole = false", False)):
            with self.subTest(flags=flags, config=config), tempfile.TemporaryDirectory() as tmp:
                if config != CONFIG:
                    path = Path(tmp) / "off.toml"
                    path.write_text(CONFIG.read_text(encoding="utf-8").replace("[data]\n", f"[data]\n{config}\n"),
                                    encoding="utf-8")
                    config = path
                asked.clear()
                with self.assertRaisesRegex(RuntimeError, "past the folders"):
                    self.main(tmp, *flags, config=config, chosen=chosen)
                self.assertEqual(asked, [whole])
        with tempfile.TemporaryDirectory() as tmp:
            old = self.run_id().replace("-vg9_", "-vg3_")
            self.unfinished(tmp, old, arch="value_gated", version=3)
            asked.clear()
            with self.assertRaisesRegex(RuntimeError, f"resuming {old}$"):
                self.main(tmp, "--legacy-vg3", "--resume", chosen=chosen)
            self.assertEqual(asked, [False])

    def test_a_config_that_pins_another_version_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "pinned.toml"
            config.write_text(CONFIG.read_text(encoding="utf-8").replace(
                'arch = "value_gated"', 'arch = "value_gated"\narch_version = 1'), encoding="utf-8")
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                self.main(tmp, config=config)
            self.assertFalse((Path(tmp) / "runs").exists())

    def test_a_resumed_run_compares_its_config(self):
        """What train.main checks once the run's config is known: every key but the decoder's
        defaults of before the switch (run.json of a historical run has no model.backend)."""
        before = info(status="running")["config"]
        now = json.loads(json.dumps(before))
        self.assertEqual(common.config_changes(before, now), [])
        now["train"]["lr"] = 2e-3
        now["chat"] = {"instruction_rate": 0.5}
        self.assertEqual(common.config_changes(before, now), ["chat", "train.lr"])


def fingerprint(arch: str, version: int | str | None = None) -> tuple[str, list[float]]:
    """A tiny decoder of `arch` with fixed weights: its parameter names and shapes, and four
    numbers of its logits on fixed tokens. Weights trained under one version must give the
    same numbers under another code of that version."""
    import hashlib

    import torch
    from training.model import build
    m = {"arch": arch, "hidden_size": 32, "layers": 2, "heads": 2, "kv_heads": 2, "head_dim": 16, "ffn": 64,
         "context": 16, "rope_theta": 10000.0, "tie_embeddings": True}
    if arch == "qwen3":
        m["backend"] = "native"
    if version is not None:
        m["arch_version"] = version
    model = build({"model": m}, 61, 0, 0)
    model.eval()
    weights = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for _, p in sorted(model.named_parameters()):
            p.copy_(torch.randn(p.shape, generator=weights) * 0.5)
        logits = model(torch.arange(12).reshape(1, 12) * 5 % 61).logits[0].double()
    shapes = "\n".join(f"{n}:{tuple(p.shape)}" for n, p in sorted(model.state_dict().items()))
    return (hashlib.sha256(shapes.encode()).hexdigest()[:12],
            [float(x) for x in (logits.sum(), logits.abs().sum(), logits[-1, :4].sum(), logits[3, 7])])


class DecoderVersions(unittest.TestCase):
    """A decoder's version goes up when its code makes old weights mean something else."""

    KNOWN = {("qwen3", 1): ("5fcec3d99332", [112.0384, 1051.9629, -0.5559, -0.6404]),
             ("value_gated", 1): ("faa75bd6c457", [-65.4374, 1068.069, 2.7581, 0.2622]),
             ("value_gated", 2): ("faa75bd6c457", [-45.1237, 1056.1491, 3.0001, 0.4624])}

    # vg2.1 changes training arithmetic only. Existing weights must produce identical logits.
    KNOWN["value_gated", "2.1"] = KNOWN["value_gated", 2]
    KNOWN["value_gated", 3] = ("2af9a797988b", [-149.6384, 497.2726, -1.7023, -1.5257])
    # vg3.1 is vg3's network on another tokenizer (common.NETWORKS): the same numbers here.
    KNOWN["value_gated", "3.1"] = KNOWN["value_gated", 3]
    KNOWN["value_gated", 4] = ("c1a2ce6fa973", [-70.7013, 487.9032, -0.9634, -1.3806])

    KNOWN["value_gated", "4.1"] = KNOWN["value_gated", 4]
    KNOWN["value_gated", 5] = ("7c857d60e77f", [-323.9125, 966.0535, -1.0765, -2.0397])
    KNOWN["value_gated", "5.1"] = KNOWN["value_gated", 5]
    KNOWN["value_gated", 6] = ("6e57b84dd37f", [-18.8297, 748.4512, 0.3322, -1.4103])

    KNOWN["value_gated", "6.1"] = KNOWN["value_gated", 6]
    KNOWN["value_gated", 7] = ("3437d958fb9c", [-15.1491, 739.3478, 5.0167, 1.4002])

    KNOWN["value_gated", 8] = ("ed33157e0a80", [-35.6247, 865.5871, 0.4192, 3.4694])

    KNOWN["value_gated", "8.1"] = KNOWN["value_gated", 8]
    KNOWN["value_gated", 9] = ("ed33157e0a80", [-36.8772, 865.9288, 0.35159, 3.43224])

    def test_a_decoders_outputs_change_only_with_its_version(self):
        current = {(arch, version) for arch, (_, version) in common.DECODERS.items()}
        for arch, version in sorted(current | set(self.KNOWN), key=str):
            with self.subTest(arch=arch, version=version):
                shapes, numbers = fingerprint(arch, None if (arch, version) in current else version)
                why = (f"{arch} v{version}: the weights or the forward pass changed, so checkpoints of this version "
                       f"would mean something else. Raise its version in common.DECODERS and add its fingerprint "
                       f"to KNOWN ({shapes}, {[round(x, 4) for x in numbers]}). If old checkpoints still give "
                       f"the same outputs and only the rounding moved, replace the numbers of this version "
                       f"(training/README.md#decoder-versions)")
                self.assertIn((arch, version), self.KNOWN, why)
                known_shapes, known = self.KNOWN[(arch, version)]
                self.assertEqual(shapes, known_shapes, why)
                for got, want in zip(numbers, known):
                    self.assertAlmostEqual(got, want, delta=1e-3 * max(1.0, abs(want)), msg=why)

    def test_a_change_of_the_forward_pass_is_seen(self):
        from training import value_gated
        with patch.object(value_gated.ValueGatedLayer, "mix_values", lambda self, z, v, first_v: v):
            _, numbers = fingerprint("value_gated")
        version = common.arch_version("value_gated")
        self.assertGreater(abs(numbers[1] - self.KNOWN[("value_gated", version)][1][1]), 1.0)


if __name__ == "__main__":
    unittest.main()
