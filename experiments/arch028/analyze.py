"""Re-score the 0.28.0 screen from saved greedy completions and audit each pairing."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median

from training import bench

HERE = Path(__file__).parent
ARMS = ("base", "head", "dynamic", "conv")
LABELS = dict(base="Value + Gated", head="Per head", dynamic="Per token and head", conv="Dynamic QKV convolution")
SIZES = "sml"
SEEDS = range(3)
SOURCE = "7a125e71d81b6297140e2f9de958bbcadfb82474"
CASES = "a1d9f41872deebdcbb6f42120ecdf464e9129bcbd7d5f1f66caddcf65dbd200f"
DATA = "bfe72bc9a0dc02a852930739fa15bed915e33b1d87a74e1340d9711cce435dff"
BOOKS = "568240e874045ce5e85f5880b6ed439b82535e464eeca1ebdaa2d8d5edbd0767"
BPE = "e0eed52b244c9067f0359fdf0afab90fdf916ea39204b19a15b832f56dd27ac5"
CONFIGS = {
    "s": "e3ae42102f9767a01eda5788b70669f0e90b24456f5b6c1dd4dc2ce163a895cc",
    "m": "c359e5895189d1091b3ac542bf63e5dbcdcccbb1edb13cf23bdb791722509643",
    "l": "ab65de98bf2f6e5664f89591678ad6c7161530f90420e7df1ddd04d984357cea",
}


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(folder, size, seed, arm, items):
    r = json.loads((folder / "metrics.json").read_bytes())
    require(r["complete"] and not r["cpu"] and r["compiled"] and r["source"] == SOURCE, "source")
    require((r["arm"], r["seed"]) == (arm, seed) and digest(r["cfg"]) == CONFIGS[size], "cell")
    require(digest(r["data"]) == DATA and digest(r["books"]) == BOOKS and r["bpe"] == BPE, "inputs")
    require(r["bench_hash"] == CASES == digest(items), "benchmark")
    m = r["cfg"]["model"]
    w, n = m["hidden_size"], m["layers"]
    cap = w * 8193 + n * (4*w*w + 3*w*m["ffn"] + 2*w + 2*m["head_dim"])
    require(cap == r["ceiling"] and 0 <= cap - r["parameters"]["total"] < 24*w, "parameter budget")
    e, = r["epochs"]
    require(e["steps"] == r["steps"] == 2673 and len(e["packed"]) == 64, "text epoch")
    windows = e["windows"]
    require(len(windows) == math.ceil(e["steps"]/100), "window count")
    for j, window in enumerate(windows, 1):
        require(window["step"] == min(j*100, e["steps"]) and math.isfinite(window["loss"])
                and window["tokens"] > 0 and 0 < window["seconds"] < r["wall_s"], "text window")
    require(sum(x["tokens"] for x in windows) == e["targets"] and e["peak_allocated"] > 0, "targets")
    require(sum(x["seconds"] for x in windows) < r["wall_s"] < math.inf, "timing")
    c = r["chat"]
    require(c["steps"] == round(e["steps"]*.05) and c["tokens"] > 0 and c["lr"] == .0001, "chat")
    require(len(c["ids"]) == len(c["masks"]) == 64 and c["instructions"]["records"] > 0, "chat inputs")
    log = [json.loads(line) for line in (folder / "chat.jsonl").read_bytes().splitlines()]
    steps = [x["step"] for x in log]
    require(steps == sorted(set(steps)) and steps[0] > e["steps"] and steps[-1] == e["steps"] + c["steps"]
            and log[-1]["tokens"] == c["tokens"], "chat steps")
    require(all(x["phase"] == "chat" and x["lr"] == c["lr"] and math.isfinite(x["loss"]) for x in log),
            "chat optimizer")
    for row in (e, r["final"]):
        for split in ("valid/mean", "probe/mean"):
            require(0 <= row[split]["accuracy"] <= 1 and math.isfinite(row[split]["bpc_answers"]), split)
    a = json.loads((folder / "answers.json").read_bytes())
    require(len(items) == len(a["answers"]) == len(a["ended"]) == 977, "answer count")
    rows = bench.score(items, a["answers"], a["ended"])
    require(dict(bench.totals(rows), ended=sum(a["ended"])) == r["bench"], "greedy scores")
    return r


def pairing(r):
    e, = r["epochs"]
    return (e["packed"], e["targets"], [w["tokens"] for w in e["windows"]], r["schedule"], r["chat"])


def audit(root):
    items = bench.items()
    runs = {}
    for seed in SEEDS:
        for size in SIZES:
            for arm in ARMS:
                folder = root / str(seed) / size / arm
                r = runs[size, seed, arm] = read(folder, size, seed, arm, items)
                base = runs[size, seed, "base"]
                require(base["environment"] == r["environment"], "different device or runtime")
                require(pairing(r) == pairing(runs["s", seed, "base"]), f"inputs differ at {folder}")
                require(r["parameters"] == runs[size, 0, arm]["parameters"], "shape drift")
                if arm == "conv":
                    require(r["parameters"]["total"] == base["parameters"]["total"], "filter budget")
    require(len({runs["s", seed, "base"]["epochs"][0]["packed"] for seed in SEEDS}) == 3, "seed reuse")
    cost = json.loads((root / "cost.json").read_bytes())
    jobs = [x for x in cost["rentals"] if x["completed"]]
    require(sorted(x["tasks"] for x in jobs) == sorted([[s+str(k)] for s in SIZES for k in SEEDS]), "leases")
    require(len(cost["rentals"]) == 9, "check host changes before interpreting timing")
    require(abs(sum(x["charged_usd"] for x in cost["rentals"]) - cost["charged_usd"]) < .0001, "billing")
    return runs, cost


def passed(r):
    return r["bench"]["all"]["passed"]


def rate(r):
    windows = r["epochs"][0]["windows"][1:]
    return sum(x["tokens"] for x in windows) / sum(x["seconds"] for x in windows)


def accuracy(r, split="valid", before=False):
    row = r["epochs"][0] if before else r["final"]
    return 100 * row[split+"/mean"]["accuracy"]


def ratios(runs, sizes, arm, metric):
    return [100*(metric(runs[s, k, arm])/metric(runs[s, k, "base"])-1) for s in sizes for k in SEEDS]


def deltas(runs, sizes, arm):
    return [passed(runs[s, k, arm])-passed(runs[s, k, "base"]) for s in sizes for k in SEEDS]


def sample(runs, sizes, arm):
    return [runs[s, k, arm] for s in sizes for k in SEEDS]


def summary(runs):
    lines = ["| Decoder | S / 977 | M / 977 | L / 977 | Mean / 977 | Wins–ties–losses | Valid exact | Probe exact | Warm targets/s vs base | Wall time vs base |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        group = sample(runs, SIZES, arm)
        delta = deltas(runs, SIZES, arm)
        counts = " | ".join(f"{mean(map(passed, sample(runs, size, arm))):.2f}" for size in SIZES)
        score = f"{sum(x>0 for x in delta)}–{delta.count(0)}–{sum(x<0 for x in delta)}"
        speed = f"{mean(ratios(runs, SIZES, arm, rate)):+.1f}%"
        wall = f"{mean(ratios(runs, SIZES, arm, lambda r: r['wall_s'])):+.1f}%"
        if arm == "base":
            score = speed = wall = "reference"
        lines.append(f"| {LABELS[arm]} | {counts} | {mean(map(passed, group)):.2f} | {score} | "
                     f"{mean(map(accuracy, group)):.2f}% | {mean(accuracy(r, 'probe') for r in group):.2f}% | {speed} | {wall} |")
    return "\n".join(lines)


def report(runs, cost):
    lines = ["# Value + Gated architecture screen on 0.28.0", "",
             "All 36 runs use one text epoch at LR 0.001 followed by a 5% chat phase.",
             "Within a seed, text batches, chat IDs and loss masks match across variants and sizes.",
             "Each group of four ran on one GPU. All answers were re-scored locally.", "",
             "## Post-chat results", "", summary(runs), "",
             "Each size averages seeds 0–2. Overall means give the nine groups equal weight.",
             "Wins compare benchmark counts with the scalar model for the same size and seed.",
             "Timing changes average the nine paired percentage differences.",
             "Higher throughput is better. Lower wall time is better.",
             "Valid and probe are exact answer accuracy averaged over six languages.", "",
             "## Sensitivity to the seed", "",
             "Mean change in checks passed against the scalar model. Each seed column averages",
             "S, M and L. The last two columns give the range across the three ways to leave",
             "out one seed. These bounds describe sensitivity to seed selection.", "",
             "| Decoder | Seed 0 | Seed 1 | Seed 2 | All seeds | Two-seed minimum | Two-seed maximum |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS[1:]:
        delta = deltas(runs, SIZES, a)
        per_seed = [mean(delta[k::3]) for k in SEEDS]
        drop = [mean(x for j, x in enumerate(per_seed) if j != k) for k in SEEDS]
        values = [*per_seed, mean(delta), min(drop), max(drop)]
        lines.append(f"| {LABELS[a]} | " + " | ".join(f"{x:+.2f}" for x in values) + " |")
    lines.extend(["", "## Performance by size", "",
                  "| Size | Decoder | Parameters | Warm targets/s | Warm vs base | Wall seconds | Wall vs base | Peak GiB |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for s in SIZES:
        for a in ARMS:
            rr = sample(runs, s, a)
            lines.append(f"| {s.upper()} | {LABELS[a]} | {rr[0]['parameters']['total']:,} | "
                         f"{mean(map(rate, rr)):,.0f} | {mean(ratios(runs, s, a, rate)):+.1f}% | "
                         f"{mean(r['wall_s'] for r in rr):.1f} | "
                         f"{mean(ratios(runs, s, a, lambda r: r['wall_s'])):+.1f}% | "
                         f"{mean(r['epochs'][0]['peak_allocated'] for r in rr)/2**30:.2f} |")
    lines.extend(["", "Warm throughput excludes the first 100 text updates of each run and counts",
                  "non-padding targets. Wall time includes compilation, packing, validation, chat",
                  "and generation. It excludes shared setup. Compilation caches can persist between",
                  "arms. Peak memory is the maximum allocated by PyTorch during text training.", "",
                  "## All paired comparisons", "",
                  "| Size | Seed | Order | Decoder | Passed / 977 | Change | Valid before chat | Valid after chat | Probe after chat | Warm targets/s | Warm vs base | Wall seconds |",
                  "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for s in SIZES:
        for k in SEEDS:
            shift = (k + SIZES.index(s)) % len(ARMS)
            for i, a in enumerate(ARMS[shift:] + ARMS[:shift], 1):
                r = runs[s, k, a]
                lines.append(f"| {s.upper()} | {k} | {i} | {LABELS[a]} | {passed(r)} | "
                             f"{deltas(runs, s, a)[k]:+d} | {accuracy(r, before=True):.2f}% | "
                             f"{accuracy(r):.2f}% | {accuracy(r, 'probe'):.2f}% | "
                             f"{rate(r):,.0f} | {ratios(runs, s, a, rate)[k]:+.1f}% | {r['wall_s']:.1f} |")
    for title, key in (("Skill", "by_skill"), ("Language", "by_lang")):
        lines.extend(["", f"## {title} breakdown", "", "Mean checks passed per run across S, M and L.", "",
                      f"| {title} | Checks | " + " | ".join(LABELS.values()) + " |", "|---|---:|---:|---:|---:|---:|"])
        for name, row in runs["s", 0, "base"]["bench"][key].items():
            counts = [mean(r["bench"][key][name]["passed"] for r in sample(runs, SIZES, a)) for a in ARMS]
            lines.append(f"| {name} | {row['total']} | " + " | ".join(f"{x:.2f}" for x in counts) + " |")
    lines.extend(["", "## Input audit", "",
                  "| Seed | Text steps | Text targets | Chat steps | Chat targets | Instruction records | Packed SHA-256 |",
                  "|---:|---:|---:|---:|---:|---:|---|"])
    for k in SEEDS:
        r = runs["s", k, "base"]
        e, c = r["epochs"][0], r["chat"]
        lines.append(f"| {k} | {e['steps']} | {e['targets']:,} | {c['steps']} | {c['tokens']:,} | "
                     f"{c['instructions']['records']} | {e['packed']} |")
    lines.extend(["", f"Vast.ai charged USD {cost['charged_usd']:.3f} for the [nine rentals](results/cost.json).",
                  f"Source revision {SOURCE}.", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE / "results")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    runs, cost = audit(args.root)
    md = report(runs, cost)
    path = HERE / "RESULTS.md"
    if args.check:
        require(path.read_text(encoding="utf-8") == md, "outdated tables")
    else:
        path.write_text(md, encoding="utf-8", newline="\n")
    print(summary(runs))
    for arm in ARMS[1:]:
        print(arm, "mean change", round(mean(deltas(runs, SIZES, arm)), 2),
              "median % warm throughput change", round(median(ratios(runs, SIZES, arm, rate)), 2),
              "mean % wall time change", round(mean(ratios(runs, SIZES, arm, lambda r: r["wall_s"])), 2))
