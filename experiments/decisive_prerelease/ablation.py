"""The ablation's reading rule (README.md#the-ablation), as written before its runs: L with each
change alone against the release's L and against the L with all three.

    python -m training.bench <run id> --chat                    # each of the three runs first
    python -m experiments.decisive_prerelease.ablation RELEASE_RUNS [OUR_RUNS]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

from experiments.decisive_prerelease import compare
from training.common import RUNS

ARMS = {"dw": {("targets",)}, "whole": {("data", "whole")}, "more": {("data", "pretend_per")}}
TAG = "pre035-abl"
SKILLS = ("belief", "chat", "yaml")      # the skills that moved the same way at every size


def arm_folder(root: Path, arm: str) -> Path:
    found = sorted(root.glob(f"*_qwen3-l-c-e10-{arm}-families-*-{TAG}_d*_s0"))
    if len(found) != 1:
        raise SystemExit(f"{arm}: no single run in {root}: {[p.name for p in found]}")
    return found[0]


def differs(a: dict, b: dict, allowed: set) -> list:
    fa, fb = compare.flat(a["info"]["config"]), compare.flat(b["info"]["config"])
    allowed = allowed | {("name",), ("tag",)}
    return sorted(str(k) for k in set(fa) | set(fb)
                  if fa.get(k) != fb.get(k) and not any(k[:len(c)] == c for c in allowed))


def against(name: str, ours: dict, other: dict) -> None:
    n = other["bench"]["all"]["total"]
    limit, _ = compare.bench_bound("l", n)
    d = ours["bench"]["all"]["passed"] - other["bench"]["all"]["passed"]
    parts = [f"bench {d:+d} (±{limit:.0f}: {compare.reading(d, limit)})"]
    for key in ("valid", "probe"):
        diff = 100 * (ours["info"]["result"][key]["accuracy"] - other["info"]["result"][key]["accuracy"])
        lim = 2 * math.sqrt(2) * compare.spread("l", key)[0]
        parts.append(f"{key} {diff:+.2f} pp (±{lim:.2f}: {compare.reading(diff, lim)})")
    for skill in SKILLS:
        b, a = other["bench"]["by_skill"][skill], ours["bench"]["by_skill"].get(skill, {"passed": 0})
        p = b["passed"] / b["total"]
        lim = 2 * math.sqrt(2 * p * (1 - p) * b["total"])
        sd = a["passed"] - b["passed"]
        parts.append(f"{skill} {sd:+d} of {b['total']} (±{lim:.0f})")
    print(f"   vs {name}: " + "; ".join(parts))


def main(release_root: Path, our_root: Path) -> None:
    release = compare.load(compare.run_folder(release_root, "l", "release"))
    every = compare.load(compare.run_folder(our_root, "l", "ours"))
    for side, run in (("release", release), ("all three", every)):
        r = run["info"]["result"]
        print(f"{side}: bench {run['bench']['all']['passed']} of {run['bench']['all']['total']}, "
              f"valid {100 * r['valid']['accuracy']:.2f}, probe {100 * r['probe']['accuracy']:.2f}, "
              + ", ".join(f"{s} {run['bench']['by_skill'][s]['passed']}" for s in SKILLS))
    for arm, keys in ARMS.items():
        run = compare.load(arm_folder(our_root, arm))
        extra = differs(release, run, keys)
        if extra:
            raise SystemExit(f"{arm}: differs from the release past its one change: {extra}")
        r = run["info"]["result"]
        print(f"{arm} alone: bench {run['bench']['all']['passed']}, valid {100 * r['valid']['accuracy']:.2f}, "
              f"probe {100 * r['probe']['accuracy']:.2f}; tokenizer {run['info']['tokenizer']['name']}")
        against("release L", run, release)
        against("all three", run, every)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) == 3 else RUNS)
