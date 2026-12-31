"""One seed of the decisive-words pilot (PREREG.md) on one machine: each arm in turn,
then its bench in the chat template. Its run folder, its time and a hash of its final
weights are kept in the results.

    python -m experiments.decisive.run 0 t0 tok more dw experiments/decisive/results/s0

The launcher's agent starts it again when it fails. An arm with a record is then
skipped, a finished run is only benched, and an unfinished one goes on from its
last.pt (`--resume`, saved every SAVE_MINUTES). The time kept is the run's own clock
(run.json `seconds`), which goes on across resumptions and leaves out loading the data.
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

SAVE_MINUTES = 10
ARMS = {
    "t0": "training/configs/qwen3-s-c-fast-x3-det.toml",
    "tok": "training/configs/qwen3-s-c-fast-x3-det-whole.toml",
    "more": "training/configs/qwen3-s-c-fast-x3-det-more8.toml",
    "dw": "training/configs/qwen3-s-c-fast-x3-det-dw64.toml",
}


def run_folder(config: str, seed: int, needed: bool = True) -> Path | None:
    """The run the trainer made of a config and seed; None when there is none yet
    and it is not `needed`."""
    cfg = tomllib.loads((common.REPO / config).read_text(encoding="utf-8"))
    cfg["books"] = common.book_config(cfg)
    name = common.run_name(cfg)
    found = sorted(common.RUNS.glob(f"*_{name}_d{common.stats()['version']}_s{seed}"))
    if not found and not needed:
        return None
    if len(found) != 1:
        raise SystemExit(f"no single run of {name} seed {seed}: {found}")
    return found[0]


def finished(folder: Path | None) -> bool:
    return folder is not None and common.read_json(folder / "run.json").get("status") == "done"


def weights_hash(folder: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(folder.rglob("*.safetensors")):
        h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("seed", type=int)
    ap.add_argument("arms", nargs="+", help=f"of {sorted(ARMS)}, in the order to train them, then the results folder")
    a = ap.parse_args()
    *arms, out = a.arms
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        config = ARMS[arm]
        kept = out / f"{arm}.json"
        if kept.exists():
            print(f"{arm}: done before ({kept})", flush=True)
            continue
        started = time.time()
        if finished(run_folder(config, a.seed, needed=False)):
            print(f"{arm}: trained before, benching it", flush=True)
        else:
            subprocess.run([sys.executable, "-u", "-m", "training.train", config, "--seed", str(a.seed),
                            "--resume", "--save-minutes", str(SAVE_MINUTES)], check=True)
        walled = time.time() - started
        folder = run_folder(config, a.seed)
        subprocess.run([sys.executable, "-u", "-m", "training.bench", folder.name, "--chat"], check=True)
        info = common.read_json(folder / "run.json")
        record = {"arm": arm, "config": config, "seed": a.seed, "run": folder.name,
                  "train_seconds": info["seconds"], "wall_seconds": round(walled, 1),
                  "resumed": len(info.get("resumed", [])),
                  "bench_seconds": round(time.time() - started - walled, 1),
                  "final_weights_sha256": weights_hash(common.CHECKPOINTS / folder.name / "final"),
                  "environment": common.environment()}
        shutil.copytree(folder, out / folder.name, dirs_exist_ok=True)
        kept.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        print("done", json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
