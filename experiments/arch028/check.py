"""Audit the twelve results for a size-balanced, matched seed."""

import argparse
import json
import math
from pathlib import Path

from training import bench
from .run import ARMS, BPE, pair_key


def check(root, cpu):
    seen = []
    for size in "sml":
        entries = []
        print(size.upper())
        for arm in ARMS:
            folder = root / size / arm
            r = json.loads((folder / "metrics.json").read_bytes())
            assert r["complete"] and r["arm"] == arm and r["cpu"] is cpu
            assert r["data"]["version"] == "0.28.0" and r["bpe"] == BPE
            assert r["cfg"]["name"] == f"qwen3-{size}-c-e10"
            assert r["parameters"]["total"] <= r["ceiling"]
            assert sum(e["steps"] for e in r["epochs"]) == r["steps"]
            assert all(math.isfinite(w["loss"]) for e in r["epochs"] for w in e["windows"])
            assert r["chat"]["tokens"] > 0
            assert all(math.isfinite(r["final"][k]["bpc_answers"]) for k in ("valid/mean", "probe/mean"))
            if entries:
                assert pair_key(entries[0]) == pair_key(r), f"input mismatch at {size}/{arm}"
            entries.append(r)
            text = sum(e["targets"] for e in r["epochs"])
            if cpu:
                assert r["cache_max_error"] <= 1e-4
                print(arm, "params", r["parameters"]["total"], "text/chat targets", text,
                      r["chat"]["tokens"], "cache error", f"{r['cache_max_error']:.3g}")
            else:
                answers = json.loads((folder / "answers.json").read_bytes())
                items = bench.items()
                assert len(items) == len(answers["answers"]) == len(answers["ended"]) == 977
                results = bench.score(items, answers["answers"], answers["ended"])
                assert dict(bench.totals(results), ended=sum(answers["ended"])) == r["bench"]
                wins = [w for e in r["epochs"] for w in e["windows"]][1:]
                throughput = sum(w["tokens"] for w in wins) / sum(w["seconds"] for w in wins)
                print(arm, "valid %", round(100*r["final"]["valid/mean"]["accuracy"], 2),
                      "passed / 977", r["bench"]["all"]["passed"], "warm tok/s", round(throughput))
        seen.append(entries[0])
    assert len({r["seed"] for r in seen}) == 1
    assert all(r["chat"] == seen[0]["chat"] and r["data"] == seen[0]["data"] for r in seen)
    for r in seen[1:]:
        assert [e["packed"] for e in r["epochs"]] == [e["packed"] for e in seen[0]["epochs"]]
    print("All 12 input streams and chat masks match.")
    if cpu:
        print("CPU correctness check only. No ranking by quality or speed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    check(args.root, args.cpu)
