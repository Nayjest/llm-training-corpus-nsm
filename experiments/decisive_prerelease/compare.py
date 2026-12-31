"""The reading rule of README.md, as written before the runs: each size's bench against the
release's own seed-0 run, the bound from the recipe's seed spread, the skills, the signs.

    python -m experiments.decisive_prerelease.compare            # after the runs come home

The control is the release's vg2.1 run at each size (`stock`, no weight averaging), from
the release study's archive (CONTROL). Its answers are graded here again with this
checkout's bench, 6.0.0: the same 2,098 checks it was scored on.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

from training import bench, data
from training.common import REPO

CONTROL = "b4798d84592596b08e68ee6b9a14d15ca1aa16f3"     # codex/vg21-finalists-035: experiments/final035
CONTROL_RUNS = {"s": "final035-base-ms/s-base", "m": "final035-base-ms/m-base", "l": "final035-base-l/l-base"}
SPREAD = REPO / "experiments" / "confirm_sat" / "results"   # three seeds of the recipe, 977 checks
HERE = Path(__file__).parent
SIZES = ("s", "m", "l")


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _git(path: str) -> bytes:
    return subprocess.run(["git", "show", f"{CONTROL}:experiments/final035/results/{path}"],
                          cwd=REPO, check=True, capture_output=True).stdout


def control(size: str, items: list[dict]) -> dict:
    """The release's bench at a size, graded again; its stored score must come out."""
    packet = json.loads(gzip.decompress(_git(f"{CONTROL_RUNS[size]}/stock/answers.json.gz")))
    prompts = [data.chat_prompt(bench.chat_messages(i)) for i in items]
    access = [data.chat_prompt([{"role": "user", "content": q["question"]}]) for q in packet["access"]]
    if packet["prompts_sha256"] != _digest(prompts + access):
        raise SystemExit(f"{size}: the control was asked other questions")
    n = len(items)
    found = bench.totals(bench.score(items, packet["answers"][:n], packet["ended"][:n]))
    stored = json.loads(_git(f"{CONTROL_RUNS[size]}/stock/summary.json"))["score"]["passed"]
    if found["all"]["passed"] != stored:
        raise SystemExit(f"{size}: the control grades {found['all']['passed']} here, {stored} there")
    return found


def ours(size: str) -> dict:
    found = sorted((HERE / "results" / size).glob("*/eval/d*/summary.json"))
    if len(found) != 1:
        raise SystemExit(f"{size}: no single run in results/{size}: {found}")
    return json.loads(found[0].read_text(encoding="utf-8"))["bench_chat"]


def bound(size: str, n: int) -> float:
    """2·√2·sd: two seeds differ by √2·sd. The sd is the recipe's three-seed spread
    of the bench total, scaled by √n from the 977 checks it was measured on."""
    seeds = [json.loads((SPREAD / f"{size}{s}-base" / "metrics.json").read_text(encoding="utf-8"))
             ["bench"]["all"] for s in range(3)]
    sd = statistics.stdev(x["passed"] for x in seeds) * math.sqrt(n / seeds[0]["total"])
    return 2 * math.sqrt(2) * sd, sd


def reading(diff: float, limit: float) -> str:
    return "no detectable change" if abs(diff) <= limit else ("better" if diff > 0 else "worse")


def main() -> None:
    items = bench.items()
    print(f"bench {bench.runner().VERSION}, {len(items)} checks; control {CONTROL[:8]}")
    got, sds = {}, {}
    for size in SIZES:
        base, arm = control(size, items), ours(size)
        if arm["all"]["total"] != base["all"]["total"]:
            raise SystemExit(f"{size}: {arm['all']['total']} checks against {base['all']['total']}")
        limit, sds[size] = bound(size, base["all"]["total"])
        diff = arm["all"]["passed"] - base["all"]["passed"]
        got[size] = (base, arm, diff)
        print(f"{size.upper()}: {arm['all']['passed']} − {base['all']['passed']} = {diff:+d}"
              f"  (bound ±{limit:.0f}: {reading(diff, limit)})")
    mean = statistics.mean(d for _, _, d in got.values())
    limit = 2 * math.sqrt(2) * math.sqrt(sum(sd * sd for sd in sds.values())) / len(SIZES)
    signs = {(d > 0) - (d < 0) for _, _, d in got.values()}
    print(f"mean of the three: {mean:+.1f} (bound ±{limit:.0f}: {reading(mean, limit)}); "
          f"signs {'agree' if len(signs) == 1 else 'differ'}")
    print("\nskills: ours − release at S, M, L; * where all three pass the binomial bound the same way")
    for skill in sorted(got["s"][0]["by_skill"]):
        diffs, past = [], []
        for size in SIZES:
            base, arm, _ = got[size]
            b, a = base["by_skill"][skill], arm["by_skill"].get(skill, {"passed": 0})
            n, p = b["total"], b["passed"] / b["total"]
            d = a["passed"] - b["passed"]
            diffs.append(d)
            past.append((d > 0) - (d < 0) if abs(d) > 2 * math.sqrt(2 * p * (1 - p) * n) else 0)
        flag = "*" if len(set(past)) == 1 and past[0] else " "
        print(f"{flag} {skill:24s} {diffs[0]:+4d} {diffs[1]:+4d} {diffs[2]:+4d}   of {got['s'][0]['by_skill'][skill]['total']}")


if __name__ == "__main__":
    main()
