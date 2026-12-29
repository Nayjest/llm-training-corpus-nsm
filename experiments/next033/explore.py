"""Generate a local, offline side-by-side view after auditing every available run."""
import argparse
import json
from pathlib import Path
from training import bench, common
from .concept_delta import operations
from .report import ARMS, BASE, HERE, RESULTS, SIZES, audit, decision, previous


def payload():
    runs = audit(partial=True)
    data = {"chat": [], "concepts": [], "models": {}, "winner": decision(runs)}
    for item in bench.items():
        data["chat"].append([item["lang"],item["skill"],item["prompt"]])
    items = common.read_json(previous.HERE/"access.json")
    ops = operations(items,common.CHECKPOINTS/"_access")
    for item,(op,_) in zip(items,ops,strict=True):
        data["concepts"].append([item["lang"],op,item["question"],item["gold"]])
    for s in SIZES:
        group = data["models"][s] = {}
        for a in (BASE, *ARMS):
            if (s, a) not in runs:
                continue
            r = runs[s,a]
            path = previous.RESULTS if a == BASE else RESULTS
            raw = common.read_json(path/s/a/"answers.json")
            group[a] = {key: [[row[0], k in r[hits]] for k, row in enumerate(raw[key])]
                        for key, hits in (("chat", "passed"), ("concepts", "concept_hits"))}
            group[a].update(seconds=r['train_seconds'], gpu=r['gpu'])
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
