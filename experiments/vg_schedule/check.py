"""Audit matched inputs, replay the greedy benchmark, and summarize paired changes."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

ARMS = {"base": "stock", "decay": "stock", "rate": "early", "both": "early"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(folder, seed, size, smoke=False):
    if not smoke:
        from training import bench
        items = bench.items()
        fingerprint = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    group = {}
    for arm, rate in ARMS.items():
        path = folder / str(seed) / size / rate / arm
        r = read(path / "metrics.json")
        if (r["seed"] != seed or r["arm"] != arm or r["early"] != (rate == "early")
                or not r["complete"] or r["cpu"] != smoke or len(r["epochs"]) != 10
                or r["cfg"]["model"]["hidden_size"] != {"s": 256, "m": 384, "l": 512}[size]
                or r["data"]["version"] != "0.28.0" or r["chat"]["lr"] != .0001):
            raise ValueError(f"{path}: wrong experiment")
        if not smoke:
            if (not r["compiled"] or r["bench_hash"] != fingerprint or len(items) != 977
                    or r["chat"]["steps"] != round(r["steps"]*.05)):
                raise ValueError(f"{path}: incomplete recipe or changed benchmark")
            outputs = read(path / "answers.json")
            if len(outputs["answers"]) != len(items) or len(outputs["ended"]) != len(items):
                raise ValueError(f"{path}: incomplete answers")
            score = bench.totals(bench.score(items, outputs["answers"], outputs["ended"]))
            if score != {k: v for k, v in r["bench"].items() if k != "ended"}:
                raise ValueError(f"{path}: cannot reproduce scores")
        if arm in ("decay", "both"):
            if max(max(e["mix"]) for e in r["epochs"][7:]) > .5 or max(r["mix"]) > .5:
                raise ValueError(f"{path}: ineffective cap")
            sibling = group["base" if rate == "stock" else "rate"]
            if r["epochs"][:5] != sibling["epochs"][:5]:
                raise ValueError(f"{path}: different prefix")
        group[arm] = r
    for field in ("data", "bpe", "cfg", "parameters", "books", "schedule", "chat", "steps", "source"):
        if any(r[field] != group["base"][field] for r in group.values()):
            raise ValueError(f"{folder}: unmatched {field}")
    for i, epochs in enumerate(zip(*(r["epochs"] for r in group.values()))):
        if len({(e["packed"], e["targets"], e["steps"]) for e in epochs}) != 1:
            raise ValueError(f"{folder}: unmatched epoch {i+1}")
        if i >= 5 and len({tuple(w["lr"] for w in e["windows"]) for e in epochs}) != 1:
            raise ValueError(f"{folder}: LR differs after epoch five")
    return group


def throughput(r):
    windows = [w for e in r["epochs"][5:] for w in e["windows"]]
    return sum(w["tokens"] for w in windows) / sum(w["seconds"] for w in windows)


def summarize(root, seeds, sizes, smoke):
    if len(set(seeds)) != len(seeds) or len(set(sizes)) != len(sizes):
        raise ValueError("duplicate seed or size would bias the average")
    groups = {(size, seed): verify(root, seed, size, smoke) for size in sizes for seed in seeds}
    for seed in seeds:
        controls = [groups[s, seed]["base"] for s in sizes]
        for r in controls[1:]:
            if (r["chat"] != controls[0]["chat"] or r["bpe"] != controls[0]["bpe"]
                    or [e["packed"] for e in r["epochs"]] != [e["packed"] for e in controls[0]["epochs"]]):
                raise ValueError(f"{seed}: mismatched training data across sizes")
    for size, seed in groups:
        group = groups[size, seed]
        print(size.upper(), seed, "inputs matched, max final Value by arm",
              {k: round(max(v["mix"]), 5) for k, v in group.items()})
    if smoke:
        print("CPU control-flow check only. No quality estimates.")
        return
    print("arm", *[s.upper() + "/977" for s in sizes], "mean/977", "delta", "wins/ties/losses")
    for arm in ARMS:
        passed = {k: g[arm]["bench"]["all"]["passed"] for k, g in groups.items()}
        delta = [v - groups[k]["base"]["bench"]["all"]["passed"] for k, v in passed.items()]
        scores = [mean(passed[s, seed] for seed in seeds) for s in sizes]
        print(arm, *[f"{v:.2f}" for v in scores], f"{mean(scores):.2f}", f"{mean(delta):+.2f}",
              f"{sum(x>0 for x in delta)}/{delta.count(0)}/{sum(x<0 for x in delta)}")
    print("Paired changes in training targets/s for epochs 6 to 10")
    for limited, reference in (("decay", "base"), ("both", "rate")):
        ratios = [throughput(g[limited]) / throughput(g[reference]) - 1 for g in groups.values()]
        print(limited, "vs", reference, f"{mean(ratios):+.2%}")
    print("Mean passed checks relative to base by skill", "rate decay both")
    for skill in sorted(next(iter(groups.values()))["base"]["bench"]["by_skill"]):
        def gains(arm):
            return mean(g[arm]["bench"]["by_skill"][skill]["passed"]
                        - g["base"]["bench"]["by_skill"][skill]["passed"] for g in groups.values())
        print(skill, *[f"{gains(arm):+.2f}" for arm in ("rate", "decay", "both")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--sizes", default="sml")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    summarize(args.root, args.seeds, args.sizes, args.cpu)
