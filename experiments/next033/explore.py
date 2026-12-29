"""Generate a local, offline side-by-side view after auditing every available run."""
import argparse
import json
from pathlib import Path
from training import bench, common
from .concept_delta import operations
from . import fresh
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
    data["fresh"] = []
    mod, updated, control = fresh.suite()
    for item in updated:
        data["fresh"].append([item["lang"],item["skill"],item["prompt"]])
    for (s, a) in runs:
        file = fresh.V2/s/(a+".json")
        if not file.exists():
            continue
        r = common.read_json(file)
        if r["weight_hash"] != runs[s,a]["weights_sha256"] or r["suite"] != control:
            raise ValueError(f"{s}/{a} benchmark 2.0.0 mismatch")
        scored = mod.score(updated, r["answers"], r["ended"])
        if mod.totals(scored) != r["scores"] or len(scored) != len(updated):
            raise ValueError(f"{s}/{a} benchmark 2.0.0 score mismatch")
        data["models"][s][a]["fresh"] = [[text,x["passed"]] for text,x in zip(r["answers"],scored,strict=True)]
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
