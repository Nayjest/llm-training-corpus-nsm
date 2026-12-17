"""Run arms x seeds one after another, one JSON per run, skipping runs
whose JSON exists (resumable).

    python -m experiments.skill_unlock.sweep --tag mul3x3 --arms trace,direct --seeds 0,1,2
    python -m experiments.skill_unlock.sweep --tag mul3x3 --arms scrambled_trace --seeds 0,1,2

`scrambled_trace` is matched to the drill phase of the same seed's
`drills_trace` run: it trains scrambled drills for exactly as many steps.
Extra arguments after `--` go to run.py unchanged.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def launch(argv: list[str], tries: int = 3, log: Path | None = None,
           module: str = "experiments.skill_unlock.run") -> bool:
    """One run in its own process: a CUDA fault (seen twice on a shared
    laptop GPU) ends that process only, and the run is tried again. With
    `log`, the run's output goes to that file instead of this one's."""
    for attempt in range(1, tries + 1):
        command = [sys.executable, "-m", module, *argv]
        if log is None:
            done = subprocess.run(command)
        else:
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a", encoding="utf-8") as f:
                done = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT)
        if done.returncode == 0:
            return True
        print(f"  exit {done.returncode} on attempt {attempt}: {' '.join(argv[:4])}", flush=True)
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    extra = [x for x in a.rest if x != "--"]
    outdir = HERE / "results" / a.tag
    for arm in a.arms.split(","):
        for seed in a.seeds.split(","):
            out = outdir / f"{arm}_s{seed}.json"
            if out.exists():
                print(f"skip {out.name}", flush=True)
                continue
            argv = ["--arm", arm.split("+")[0], "--seed", seed, "--out", str(out), *extra]
            if arm.endswith("+drills"):
                argv.append("--with-drills")
            if arm == "scrambled_trace":
                ref = outdir / f"drills_trace_s{seed}.json"
                steps = json.loads(ref.read_text(encoding="utf-8"))["phases"][0]["steps"]
                argv += ["--matched-steps", str(steps)]
            launch(argv)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
