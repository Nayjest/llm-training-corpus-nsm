"""One size of the pre-release check (README.md) on one machine: the release recipe with the
decisive-words training changes, seed 0, then the bench in the chat template. Its run folder, its
final weights, its time and a hash of the weights are kept in the results.

    python -m experiments.decisive_prerelease.run s experiments/decisive_prerelease/results/s
    python -m experiments.decisive_prerelease.run s experiments/decisive_prerelease/results/smoke-s --smoke

The launcher's agent starts it again when it fails. A size with a record is then skipped,
a finished run is only benched, and an unfinished one goes on from its last.pt
(`--resume`, saved every SAVE_MINUTES).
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
SEED = 0
SIZES = ("s", "m", "l")


def config_of(size: str) -> str:
    return f"training/configs/qwen3-{size}-c-e10-decisive.toml"


def run_folder(size: str, smoke: bool, needed: bool = True) -> Path | None:
    """The run the trainer made of a size's config; None when there is none yet and it is
    not `needed`."""
    cfg = tomllib.loads((common.REPO / config_of(size)).read_text(encoding="utf-8"))
    cfg["books"] = common.book_config(cfg, smoke=smoke)
    root = common.RUNS / "_smoke" if smoke else common.RUNS
    found = sorted(root.glob(f"*_{common.run_name(cfg)}_d{common.stats()['version']}_s{SEED}"))
    if not found and not needed:
        return None
    if len(found) != 1:
        raise SystemExit(f"no single run of {config_of(size)} seed {SEED}: {found}")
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
    ap.add_argument("size", choices=SIZES)
    ap.add_argument("out", type=Path)
    ap.add_argument("--smoke", action="store_true", help="a sliver of the recipe, end to end")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    kept = a.out / "record.json"
    if kept.exists():
        print(f"{a.size}: done before ({kept})", flush=True)
        return
    started = time.time()
    if finished(run_folder(a.size, a.smoke, needed=False)):
        print(f"{a.size}: trained before, benching it", flush=True)
    else:
        command = [sys.executable, "-u", "-m", "training.train", config_of(a.size), "--seed", str(SEED),
                   "--resume", "--save-minutes", str(SAVE_MINUTES)]
        subprocess.run(command + (["--smoke"] if a.smoke else []), check=True)
    walled = time.time() - started
    folder = run_folder(a.size, a.smoke)
    name = folder.relative_to(common.RUNS).as_posix()
    subprocess.run([sys.executable, "-u", "-m", "training.bench", name, "--chat"], check=True)
    info = common.read_json(folder / "run.json")
    weights = common.CHECKPOINTS / name / "final"
    record = {"size": a.size, "config": config_of(a.size), "seed": SEED, "run": folder.name,
              "smoke": a.smoke, "git": info.get("git", {}).get("commit"),
              "train_seconds": info.get("seconds"), "wall_seconds": round(walled, 1),
              "resumed": len(info.get("resumed", [])), "bench_seconds": round(time.time() - started - walled, 1),
              "final_weights_sha256": weights_hash(weights), "environment": common.environment()}
    shutil.copytree(folder, a.out / folder.name, dirs_exist_ok=True)
    shutil.copytree(weights, a.out / folder.name / "final", dirs_exist_ok=True)   # for later benches
    kept.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print("done", json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
