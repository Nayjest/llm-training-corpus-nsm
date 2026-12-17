"""Diagnosis ladder: start from a recipe that learns 3x3 multiplication
and change one factor at a time toward the earlier experiment's setup,
to price each factor in steps-to-mastery.

    python -m experiments.skill_unlock.ladder --seeds 0,1
    python -m experiments.skill_unlock.ladder --rungs ref,old --seeds 2

One JSON per rung and seed in results/ladder/, skipped when present.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from experiments.skill_unlock.sweep import launch

HERE = Path(__file__).resolve().parent
BASE = ["--vocab", "bytes", "--budget", "6000", "--eval-every", "250"]

# rung -> (arm, extra flags). `ref` is the working recipe: fine trace,
# least-significant digit first, fresh records, canonical prompt.
RUNGS: dict[str, tuple[str, list[str]]] = {
    "ref": ("trace", []),
    "pool192": ("trace", ["--pool", "192"]),
    "coarse_msb": ("trace", ["--style", "coarse", "--order", "msb"]),
    "msb": ("trace", ["--order", "msb"]),
    "coarse": ("trace", ["--style", "coarse"]),
    "noise": ("trace", ["--surface", "noise"]),
    "noise_rope": ("trace", ["--surface", "noise", "--pos", "rope"]),
    "old": ("trace", ["--style", "coarse", "--order", "msb", "--pool", "192",
                      "--surface", "noise", "--batch", "64"]),
    "pool512": ("trace", ["--pool", "512"]),
    "pool1k": ("trace", ["--pool", "1024"]),
    "pool2k": ("trace", ["--pool", "2048"]),
    "pool20k": ("trace", ["--pool", "20480"]),
    "direct": ("direct", []),
    "direct_msb": ("direct", ["--order", "msb"]),
    "rope": ("trace", ["--pos", "rope"]),
    "b64": ("trace", ["--batch", "64"]),
}

# the rungs reported in README §5.3; the others are defined for follow-ups
RUN = ("ref", "pool192", "pool512", "pool1k", "pool2k", "msb", "coarse", "coarse_msb",
       "noise", "noise_rope", "old")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rungs", default=",".join(RUN), help=f"default: the rungs reported; all: {','.join(RUNGS)}")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--tag", default="ladder")
    a = ap.parse_args()
    outdir = HERE / "results" / a.tag
    for rung in a.rungs.split(","):
        arm, flags = RUNGS[rung]
        for seed in a.seeds.split(","):
            out = outdir / f"{rung}_s{seed}.json"
            if out.exists():
                print(f"skip {out.name}", flush=True)
                continue
            argv = ["--arm", arm, "--seed", seed, "--out", str(out), *BASE, *flags]
            if launch(argv):
                res = json.loads(out.read_text(encoding="utf-8"))
                print(f"  rung={rung} -> steps_to={res['steps_to']}", flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
