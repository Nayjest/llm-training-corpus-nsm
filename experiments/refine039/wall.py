"""Separate early setup from sustained rates in the real mixed-length runs."""
import json
from pathlib import Path
import re
from statistics import median
import sys


def parse(path):
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.fullmatch(r"([sml]-(?:vg7|combined)) (\d+) / 2500 [-.0-9]+ ([.0-9]+)", line.strip())
        if m:
            _, step, at = m.groups()
            if step == "1":
                rows.clear()
            rows.append((int(step), float(at)))
    if not rows or rows[-1][0] != 2500:
        return None
    stamps = dict(rows)
    assert len(stamps) == len(rows)
    later = [(stamps[k] - stamps[k-250])/250 for k in range(500,2501,250)]
    steady = median(later)
    return dict(seconds=dict(rows), median_ms=1000*steady, first_250_excess=stamps[250]-250*steady,
                later_rows_s=2250*32/(stamps[2500]-stamps[250]))


def main():
    report = {}
    for arg in sys.argv[1:]:
        for path in Path(arg).rglob("r39-*.log"):
            data = parse(path)
            if data:
                key = path.stem.removeprefix("r39-")
                report[key] = data
                print(key, "initial excess (s)", round(data["first_250_excess"], 1),
                      "median later step (ms)", round(data["median_ms"], 1))
    if len(report) == 6:
        Path(__file__).with_name("mixed-timing.json").write_text(json.dumps(report, indent=1)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
