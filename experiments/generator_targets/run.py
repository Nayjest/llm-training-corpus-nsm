"""One seed of the generator-targets pilot on one machine (README.md): each arm in
turn, then its bench in the chat template; its run folder, its wall time and a hash
of its final weights are kept in the results.

    python -m experiments.generator_targets.run 0 t0 d sd out/
    python -m experiments.generator_targets.run 0 t0 out/ --tag repeat
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

from training import common

ARMS = {
    "t0": "training/configs/qwen3-s-c-fast-x3-det.toml",
    "d": "training/configs/qwen3-s-c-fast-x3-det-dw1000.toml",
    "sd": "training/configs/qwen3-s-c-fast-x3-det-soft-dw1000.toml",
}


def run_folder(config: str, seed: int, tag: str | None) -> Path:
    """The run the trainer just made of a config and seed: its name, the release, the seed."""
    cfg = tomllib.loads((common.REPO / config).read_text(encoding="utf-8"))
    if tag:
        cfg["tag"] = tag
    cfg["books"] = common.book_config(cfg)
    name = common.run_name(cfg)
    found = sorted(common.RUNS.glob(f"*_{name}_d{common.stats()['version']}_s{seed}"))
    if len(found) != 1:
        raise SystemExit(f"no single run of {name} seed {seed}: {found}")
    return found[0]


def weights_hash(folder: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(folder.rglob("*.safetensors")):
        h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("seed", type=int)
    ap.add_argument("arms", nargs="+", help=f"of {sorted(ARMS)}, in the order to train them, then the results folder")
    ap.add_argument("--tag")
    a = ap.parse_args()
    *arms, out = a.arms
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        config = ARMS[arm]
        command = [sys.executable, "-u", "-m", "training.train", config, "--seed", str(a.seed)]
        if a.tag:
            command += ["--tag", a.tag]
        started = time.time()
        subprocess.run(command, check=True)
        trained = time.time() - started
        folder = run_folder(config, a.seed, a.tag)
        subprocess.run([sys.executable, "-u", "-m", "training.bench", folder.name, "--chat"], check=True)
        benched = time.time() - started - trained
        record = {"arm": arm, "config": config, "seed": a.seed, "tag": a.tag, "run": folder.name,
                  "train_seconds": round(trained, 1), "bench_seconds": round(benched, 1),
                  "final_weights_sha256": weights_hash(common.CHECKPOINTS / folder.name / "final"),
                  "environment": common.environment()}
        shutil.copytree(folder, out / folder.name, dirs_exist_ok=True)
        (out / f"{arm}{'-' + a.tag if a.tag else ''}.json").write_text(json.dumps(record, indent=1) + "\n",
                                                                     encoding="utf-8")
        print("done", json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
