"""Build a self-contained side-by-side viewer after validating both benchmarks."""
import argparse
import json
from pathlib import Path

from training import bench, common
from .audit import HERE, RESULTS, SIZES, WEIGHTS, audit


def payload():
    runs = audit(partial=True)
    data = {"chat": [], "concepts": [], "models": {}}
    for item in bench.items():
        data["chat"].append([item["lang"], item["skill"], item["prompt"]])
    for item in common.read_json(HERE/"access.json"):
        data["concepts"].append([item["lang"], item["split"], item["question"], item["gold"]])
    for s in SIZES:
        group = data["models"][s] = []
        for v in WEIGHTS:
            if (s, v) not in runs:
                continue
            r = runs[s,v]
            a = common.read_json(RESULTS/s/v/"answers.json")
            group.append({key: [[row[0], k in r[hits]] for k, row in enumerate(a[key])]
                          for key, hits in (("chat", "passed"), ("concepts", "concept_hits"))})
    return data


def write(out):
    data = json.dumps(payload(), ensure_ascii=False, separators=(",",":")).replace("<", "\\u003c")
    html = (HERE / "viewer.html").read_text(encoding="utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.replace("/*DATA*/null", data), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    write(p.parse_args().out)
