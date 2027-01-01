"""Audit the direct probe, GPU gradient checks and throughput deltas."""
import json
from pathlib import Path
from statistics import median, mean

ROOT = Path(__file__).parent / "deltatime"


def main():
    probe = json.loads((ROOT / "probe.json").read_bytes())
    for key in ("fp32", "tf32x3"):
        cases = probe["checks"][key]
        assert set(cases) == {"standard", "limit", "no_decay", "repeated"}
        assert all(len(vector) == 6 and all(0 <= x < .0001 for x in vector) for vector in cases.values())
        assert probe["passed"][key]
        print(key, "max relative error", max(map(max, cases.values())))
    for key, times in probe["timing"].items():
        assert median(times["times_ms"]) == times["median_ms"] and len(times["times_ms"]) == 5
        print(key, times["median_ms"], "ms")

    steps = json.loads((ROOT / "steps.json").read_bytes())
    assert steps["cuda_test"] and set(steps["sizes"]) == {"s", "m", "l", "2xl"}
    changes, costs = [], []
    for size, rec in steps["sizes"].items():
        assert 0 <= rec["grad_rel"] < .03 and 0 <= rec["loss_abs"] < .01
        for key, windows in rec["timings"].items():
            assert len(windows) == 6
            assert median(32*511*24/w["seconds"] for w in windows) == rec["medians"][key]
        old, new = (rec["medians"][key] for key in ("6", "6.1"))
        gain = 100*(new/old-1)
        elapsed = 100*(old/new-1)
        if size in ("s", "m", "l"):
            changes.append(gain)
            costs.append(elapsed)
        print(size, round(old), round(new), round(gain, 3), round(elapsed, 3), rec["grad_rel"], rec["loss_abs"])
    print("S/M/L mean changes", mean(changes), mean(costs))


if __name__ == "__main__":
    main()
