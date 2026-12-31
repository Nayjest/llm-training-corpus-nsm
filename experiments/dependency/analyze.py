"""Print the pilot tables from disk and check denominators and split ownership."""

import json
from pathlib import Path
from statistics import mean
import sys


def analyze(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    n = 16 * report["each"]
    valid, probe = [set(report[k+"_ids"]) for k in ("valid", "probe")]
    assert len(valid) == len(probe) == n//8 and not valid & probe
    runs = report["runs"]
    assert [r["seed"] for r in runs] == report["seeds"]
    for run in runs:
        assert len(set(run["train_ids"])) == 6 * report["steps"]
        assert not set(run["train_ids"]) & (valid | probe)
        memo = run["lookup"]
        assert memo["entries"] == memo["seen_correct"] == memo["seen_n"] == 32 * report["steps"]
        assert memo["probe_n"] == n and memo["probe_hits"] == 0 and memo["probe_correct"] == n//2
        for arm, variants in run["test"].items():
            for result in variants.values():
                assert result["n"] == n and result["beat_n"] == result["lost_n"] == n//2
                assert result["winner"] == result["beat"] + result["lost"]
                for axis in ("condition", "source", "role"):
                    assert result[axis+"_n"] == n//2
                    assert 0 <= result[axis+"_both"] <= result["winner"]//2
            if arm == "no_source":
                assert variants["base"]["winner"] == n//2 and variants["base"]["source_both"] == 0

    print(f'{len(runs)} seeds, {n} applications, {n//2} pairs per axis per seed')
    print("arm / form | rule | role | winner | source pair | role pair | condition pair | both with base")
    for arm, variants in runs[0]["test"].items():
        for variant in variants:
            results = [r["test"][arm][variant] for r in runs]

            def pct(k, d=n):
                return f"{100 * mean(item[k] for item in results) / d:.1f}"

            print(f"{arm} / {variant}", pct("abstraction"), pct("roles"), pct("winner"),
                  *(pct(axis+"_both", n//2) for axis in ("source", "role", "condition")),
                  pct("both_with_base") if variant != "base" else "-", sep=" | ")
    print("arm | first checked validation step >= 90% | best validation % | probe correct per seed")
    for arm in runs[0]["history"]:
        curves = [run["history"][arm] for run in runs]
        assert all(c[-1][0] == report["steps"] and all(d == n for _, _, d in c) for c in curves)
        print(arm, [next((s for s, hits, d in c if hits >= .9*d), None) for c in curves],
              [round(100 * max(h/d for _, h, d in c), 1) for c in curves],
              [r["test"][arm]["base"]["winner"] for r in runs], sep=" | ")
    print("Beat-only probe correct, observed / held-out wording",
          [(r["test"]["beat_only"]["base"]["beat"], r["test"]["beat_only"]["base"]["lost"]) for r in runs])
    print("Exact lookup", runs[0]["lookup"])


if __name__ == "__main__":
    analyze(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results.json"))
