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

CONFIG = common.HERE / "configs/qwen3-4xs.toml"
FLAGS = ["--cpu", "--no-books", "--instruction-rate", "0"]


def info(started: str = "2026-12-28T16:50:24", arch: str = "qwen3", status: str = "done", **config) -> dict:
    """A run.json as training.train writes it, of `qwen3-4xs` with `arch`."""
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    cfg["model"]["arch"] = arch
    cfg.update(config)
    return {"id": "x", "status": status, "started": started, "config": cfg,
            "config_file": "training/configs/qwen3-4xs.toml"}


class Names(unittest.TestCase):
    def test_a_tag_ends_the_name_and_nothing_else_changes(self):
        cfg = {"name": "qwen3-l-c-e10", "books": {"enabled": False}, "chat": {"instruction_rate": 0.5}}
        self.assertEqual(common.run_name(cfg), "qwen3-l-c-e10-inplace0.5")           # as before
        self.assertEqual(common.run_name({**cfg, "tag": "vg"}), "qwen3-l-c-e10-inplace0.5-vg")
        self.assertEqual(common.run_name({**cfg, "tag": "vg"}, legacy_qwen3=True),
                         "qwen3-l-c-e10-inplace0.5-legacy-qwen3-vg")
        for bad in ("", "a_b", "-x", "a b", 3):
            with self.subTest(tag=bad), self.assertRaises(ValueError):
                common.run_name({**cfg, "tag": bad})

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
        self.assertIn("decoder qwen3, this one value_gated", found)
        self.assertIn("model.arch", found[2])
        self.assertTrue(common.other_run(old, info(chat={"instruction_rate": 0.0}))[0].startswith("config"))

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


class Trainer(unittest.TestCase):
    """training.train up to the point where it would read the data: what it does with the folders."""

    def main(self, tmp: str, *args: str) -> None:
        root, ckpt = Path(tmp) / "runs", Path(tmp) / "checkpoints"
        with (patch("sys.argv", ["train", str(CONFIG), *FLAGS, *args]),
              patch.object(train, "RUNS", root), patch.object(train, "CHECKPOINTS", ckpt),
              patch.object(common, "dataset", return_value={"version": "test"}),
              patch.object(train.tokenizer, "for_config", return_value="test"),
              patch.object(train.tokenizer, "load"),
              patch.object(train.data, "types", side_effect=RuntimeError("past the folders")),
              patch.object(train.torch, "load", side_effect=RuntimeError("resuming"))):
            train.main()

    def run_id(self, tag: str = "") -> str:
        name = common.run_name({"name": "qwen3-4xs", "books": {"enabled": False}, "chat": {"instruction_rate": 0},
                                **({"tag": tag} if tag else {})})           # as FLAGS make it
        return common.run_id(name, "test", 0)

    def test_a_run_of_another_decoder_under_the_same_name_is_refused(self):
        """F44: Value + Gated Attention under the id of F43's Qwen3 runs, here and on a machine
        (which always passes --resume: a finished run is not resumed)."""
        for extra in ((), ("--resume",)):
            with self.subTest(flags=extra), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp) / "runs" / self.run_id()
                common.write_json(folder / "run.json", info())
                with self.assertRaises(SystemExit) as caught:
                    self.main(tmp, *extra)
                said = str(caught.exception)
                self.assertIn("holds a run (started 2026-12-28T16:50:24, qwen3", said)
                self.assertIn("--tag <word>", said)
                self.assertIn("_qwen3-4xs-<word>_dtest_s0", said)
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
            common.write_json(folder / "run.json", info(status="running"))
            (Path(tmp) / "checkpoints" / self.run_id()).mkdir(parents=True)
            (Path(tmp) / "checkpoints" / self.run_id() / "last.pt").touch()
            with self.assertRaisesRegex(RuntimeError, "resuming"):
                self.main(tmp, "--resume")

    def test_a_resumed_run_compares_its_config(self):
        """What train.main checks once the run's config is known: every key but the decoder's
        defaults of before the switch (run.json of a historical run has no model.backend)."""
        before = info(status="running")["config"]
        now = json.loads(json.dumps(before))
        self.assertEqual(common.config_changes(before, now), [])
        now["train"]["lr"] = 2e-3
        now["chat"] = {"instruction_rate": 0.5}
        self.assertEqual(common.config_changes(before, now), ["chat", "train.lr"])


if __name__ == "__main__":
    unittest.main()
