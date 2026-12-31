import contextlib
import io
import json
import tempfile
import tomllib
import unittest
from pathlib import Path

from experiments.decisive_prerelease import compare
from training.common import REPO


def config(size: str, ours: bool, tag: str) -> dict:
    name = f"qwen3-{size}-c-e10" + ("-decisive" if ours else "")
    return {**tomllib.loads((REPO / "training" / "configs" / f"{name}.toml").read_text(encoding="utf-8")),
            "tag": tag}


def write_run(root: Path, size: str, side: str, passed: int, cfg: dict | None = None) -> None:
    ours = side == "ours"
    tag = compare.TAGS[side]
    middle = "-decisive" if ours else ""
    folder = root / f"2026-12-31_qwen3-{size}-c-e10{middle}-families-mixed-full1-vg2.1-{tag}_d0.35.0_s0"
    (folder / "eval" / "d0.35.0").mkdir(parents=True)
    info = {"status": "done", "config": cfg or config(size, ours, tag), "dataset": {"version": "0.35.0"},
            "result": {"valid": {"accuracy": 0.83}, "probe": {"accuracy": 0.81}},
            "git": {"commit": "0" * 40}, "tokenizer": {"name": "tok-whole" if ours else "tok"}}
    (folder / "run.json").write_text(json.dumps(info), encoding="utf-8")
    bench = {"all": {"passed": passed, "total": 2098},
             "by_skill": {"belief": {"passed": passed // 10, "total": 200}}}
    (folder / "eval" / "d0.35.0" / "summary.json").write_text(json.dumps({"bench_chat": bench}), encoding="utf-8")


class TestCompare(unittest.TestCase):
    def test_reads_the_two_sides_and_the_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            release, ours = Path(tmp) / "release", Path(tmp) / "ours"
            for size, base in zip(compare.SIZES, (858, 888, 918)):
                write_run(release, size, "release", base)
                write_run(ours, size, "ours", base + 50)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                compare.main(release, ours)
            text = out.getvalue()
        self.assertIn("S: bench 908 − 858 = +50 of 2098 (bound ±40: better)", text)
        self.assertIn("M: bench 938 − 888 = +50 of 2098 (bound ±90: no detectable change)", text)
        self.assertIn("signs agree", text)

    def test_refuses_configs_that_differ_past_the_three_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            release, ours = Path(tmp) / "release", Path(tmp) / "ours"
            for size in compare.SIZES:
                write_run(release, size, "release", 900)
                cfg = config(size, True, compare.TAGS["ours"])
                cfg["train"] = {**cfg["train"], "lr": 2e-3}
                write_run(ours, size, "ours", 900, cfg)
            with self.assertRaises(SystemExit) as stop, contextlib.redirect_stdout(io.StringIO()):
                compare.main(release, ours)
        self.assertIn("('train', 'lr')", str(stop.exception))


if __name__ == "__main__":
    unittest.main()
