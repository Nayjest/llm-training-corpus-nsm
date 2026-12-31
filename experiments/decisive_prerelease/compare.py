"""The reading rule of README.md, as written before the runs: each size's run against the
release's own run at the same size and seed, the bounds from the recipe's seed spread,
the skills and the signs.

    python -m training.bench <run id> --chat                    # each of the six runs first
    python -m experiments.decisive_prerelease.compare RELEASE_RUNS [OUR_RUNS]

RELEASE_RUNS is a training/runs folder that holds the release's runs (tag full035);
OUR_RUNS this checkout's training/runs, by default. Every run is benched with bench
6.0.0 in the chat template, the 2,098 checks of this checkout and of the release's.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

from training.common import REPO, RUNS

TAGS = {"release": "full035", "ours": "pre035"}
SIZES = ("s", "m", "l")
SPREAD = REPO / "experiments" / "confirm_sat" / "results"   # three seeds of the recipe
CHANGED = {("data", "whole"), ("data", "pretend_per"), ("targets",), ("name",), ("tag",)}


def run_folder(root: Path, size: str, side: str) -> Path:
    middle = "-decisive" if side == "ours" else ""
    found = sorted(root.glob(f"*_qwen3-{size}-c-e10{middle}-families-*-{TAGS[side]}_d*_s0"))
    if len(found) != 1:
        raise SystemExit(f"{side} {size}: no single run in {root}: {[p.name for p in found]}")
    return found[0]


def load(folder: Path) -> dict:
    info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if info.get("status") != "done":
        raise SystemExit(f"{folder.name}: not done")
    summary = folder / "eval" / f"d{info['dataset']['version']}" / "summary.json"
    found = json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else {}
    if "bench_chat" not in found:
        raise SystemExit(f"{folder.name}: not benched: python -m training.bench {folder.name} --chat")
    return {"info": info, "bench": found["bench_chat"], "composition": found.get("composition")}


def flat(cfg: dict, prefix: tuple = ()) -> dict:
    out = {}
    for k, v in cfg.items():
        if isinstance(v, dict):
            out.update(flat(v, prefix + (k,)))
        else:
            out[prefix + (k,)] = v
    return out


def other_differences(release: dict, ours: dict) -> list:
    """What the two runs' configs differ in past DW, TOK and MORE (CHANGED)."""
    a, b = flat(release["info"]["config"]), flat(ours["info"]["config"])
    return sorted(str(k) for k in set(a) | set(b)
                  if a.get(k) != b.get(k) and not any(k[:len(c)] == c for c in CHANGED))


def spread(size: str, key: str) -> tuple[float, int | None]:
    """The recipe's three-seed sd at a size: of the bench total (with its checks), or of
    a final accuracy in percentage points."""
    rows = [json.loads((SPREAD / f"{size}{s}-base" / "metrics.json").read_text(encoding="utf-8"))
            for s in range(3)]
    if key == "bench":
        return statistics.stdev(r["bench"]["all"]["passed"] for r in rows), rows[0]["bench"]["all"]["total"]
    return statistics.stdev(100 * r["final"][f"{key}/mean"]["accuracy"] for r in rows), None


def bench_bound(size: str, n: int) -> tuple[float, float]:
    """2·√2·sd: two seeds differ by √2·sd. The sd is scaled by √n from the checks it was
    measured on."""
    sd, measured = spread(size, "bench")
    sd *= math.sqrt(n / measured)
    return 2 * math.sqrt(2) * sd, sd


def reading(diff: float, limit: float) -> str:
    return "no detectable change" if abs(diff) <= limit else ("better" if diff > 0 else "worse")


def main(release_root: Path, our_root: Path) -> None:
    got, sds = {}, {}
    for size in SIZES:
        release, ours = (load(run_folder(release_root, size, "release")),
                         load(run_folder(our_root, size, "ours")))
        if ours["bench"]["all"]["total"] != release["bench"]["all"]["total"]:
            raise SystemExit(f"{size}: {ours['bench']['all']['total']} checks against "
                             f"{release['bench']['all']['total']}")
        extra = other_differences(release, ours)
        if extra:
            raise SystemExit(f"{size}: the configs differ past DW, TOK and MORE: {extra}")
        got[size] = (release, ours)
        n = release["bench"]["all"]["total"]
        limit, sds[size] = bench_bound(size, n)
        diff = ours["bench"]["all"]["passed"] - release["bench"]["all"]["passed"]
        print(f"{size.upper()}: bench {ours['bench']['all']['passed']} − {release['bench']['all']['passed']}"
              f" = {diff:+d} of {n} (bound ±{limit:.0f}: {reading(diff, limit)})")
        for key in ("valid", "probe"):
            a = 100 * ours["info"]["result"][key]["accuracy"]
            b = 100 * release["info"]["result"][key]["accuracy"]
            lim = 2 * math.sqrt(2) * spread(size, key)[0]
            print(f"   {key}: {a:.2f} − {b:.2f} = {a - b:+.2f} pp (bound ±{lim:.2f}: {reading(a - b, lim)})")
        print(f"   commits: release {release['info']['git']['commit'][:8]}, ours {ours['info']['git']['commit'][:8]}; "
              f"tokenizers {release['info']['tokenizer']['name']} → {ours['info']['tokenizer']['name']}")
        if ours["composition"]:
            print("   composition probe (ours only), the rule's share by layout: "
                  + ", ".join(f"{layout} {found['mean']['rule']:.3f}" for layout, found in ours["composition"].items()
                              if "mean" in found))
    diffs = [o["bench"]["all"]["passed"] - r["bench"]["all"]["passed"] for r, o in got.values()]
    limit = 2 * math.sqrt(2) * math.sqrt(sum(sd * sd for sd in sds.values())) / len(SIZES)
    signs = {(d > 0) - (d < 0) for d in diffs}
    print(f"mean of the three: {statistics.mean(diffs):+.1f} (bound ±{limit:.0f}: "
          f"{reading(statistics.mean(diffs), limit)}); signs {'agree' if len(signs) == 1 else 'differ'}")
    print(f"\nskills: ours − release at {', '.join(s.upper() for s in SIZES)}; "
          f"* where every size passes the binomial bound the same way")
    for skill in sorted(got["s"][0]["bench"]["by_skill"]):
        moved, past = [], []
        for size in SIZES:
            release, ours = got[size]
            b = release["bench"]["by_skill"][skill]
            a = ours["bench"]["by_skill"].get(skill, {"passed": 0})
            n, p = b["total"], b["passed"] / b["total"]
            d = a["passed"] - b["passed"]
            moved.append(d)
            past.append((d > 0) - (d < 0) if abs(d) > 2 * math.sqrt(2 * p * (1 - p) * n) else 0)
        flag = "*" if len(set(past)) == 1 and past[0] else " "
        print(f"{flag} {skill:24s} " + " ".join(f"{d:+4d}" for d in moved)
              + f"   of {got['s'][0]['bench']['by_skill'][skill]['total']}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) == 3 else RUNS)
