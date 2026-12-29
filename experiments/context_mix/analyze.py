"""Re-score the 0.32.0 screen from saved greedy completions and audit each pairing."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median

from training import bench, book_bench, book_cases

HERE = Path(__file__).parent
ARMS = ("base", "gqa", "partial", "bigram", "shared")
LABELS = dict(base="vg1", gqa="GQA", partial="Partial RoPE", bigram="Bigram", shared="Shared KV")
SIZES = "sml"
SEEDS = (0,)
CASES = "a1d9f41872deebdcbb6f42120ecdf464e9129bcbd7d5f1f66caddcf65dbd200f"
BOOK_CASES = "dd76c737538d4cf4c482799e943f0fbec37312d4a38b878d8a8cafe110c48dbf"
DATA = "ad2255641c85580bf5993b6412e8d7e16b340ffed1edb050713b5baefc3647b6"
BPE = "3c9ffccf76da530e5c03d68cdbcb3fa55d938a37ff4b2dfeda66a667ebb189ad"
SOURCE = "6cea6e662065f558a484f6d96c442b0597270f93"
CONFIGS = {
    "s": "50dfae55ff39ee583c321e218ae5b2aea18ae8cd84203b9da00f7ba3d1866b8c",
    "m": "2d87bad9a6fd7887ce02bb218e4b5e6b46d5d701f47b7b3d4f8581abd59ee89e",
    "l": "86409e7b530af7b18ad9054afabd41d459980ee950ed26336dd0a53358a6dcf8",
}
REFERENCE = json.loads((HERE / "replay.json").read_bytes())
SHAPES = {(x["size"], x["arm"]): x for x in json.loads((HERE / "cache.json").read_bytes())}


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(folder, size, seed, arm, items, cases):
    r = json.loads((folder / "metrics.json").read_bytes())
    require(r["complete"] and not r["cpu"] and r["compiled"] and r["source"] == SOURCE, "source")
    require((r["arm"], r["seed"]) == (arm, seed) and digest(r["cfg"]) == CONFIGS[size], "cell")
    require(digest(r["data"]) == DATA and digest(r["books"]) == REFERENCE["books"] and r["bpe"] == BPE, "inputs")
    require(r["bench_hash"] == CASES == digest(items), "benchmark")
    ref = SHAPES[size, arm]
    require(r["geometry"] == ref["geometry"] and r["kv_bytes"] == ref["kv_bytes"], "geometry or KV bytes")
    require(r["parameters"]["total"] == ref["parameters"] <= ref["baseline"] == r["baseline"] <= r["ceiling"],
            "parameter count")
    e, = r["epochs"]
    expected = REFERENCE["seeds"][str(seed)]
    require(e["steps"] == r["steps"] and [e["steps"], e["targets"], e["packed"]] == expected["text"],
            "text epoch differs from CPU replay")
    require(r["schedule"]["full_passes"] >= 1 and
            r["schedule"]["extra_prose_rows"] == expected["extra_prose_rows"], "book coverage")
    windows = e["windows"]
    require(len(windows) == math.ceil(e["steps"]/100), "window count")
    for j, window in enumerate(windows, 1):
        require(window["step"] == min(j*100, e["steps"]) and math.isfinite(window["loss"])
                and window["tokens"] > 0 and 0 < window["seconds"] < r["wall_s"], "text window")
    require(sum(x["tokens"] for x in windows) == e["targets"] and e["peak_allocated"] > 0, "targets")
    require(sum(x["seconds"] for x in windows) < r["wall_s"] < math.inf, "timing")
    c = r["chat"]
    require([c["steps"], c["tokens"], c["ids"], c["targets"]] == expected["chat"],
            "chat tokens or loss masks differ from CPU replay")
    require(c["steps"] == round(e["steps"]*.05) and c["tokens"] > 0 and c["lr"] == .0001, "chat")
    require(len(c["ids"]) == len(c["targets"]) == 64 and c["instructions"]["records"] > 0, "chat inputs")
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
    r["passed_ended"] = sum(row["passed"] and row["ended"] for row in rows)
    r["successes"] = {i for i, row in enumerate(rows) if row["passed"]}
    replies = json.loads((folder / "book_replies.json").read_bytes())
    suite = {(i.lang, i.case_id, g): i for i in cases for g in "AB"}
    require(len(replies) == len(suite) == 540, "book prompt count")
    rows = [book_bench.response(suite.pop((lang, idx, gold)), gold, reply, ended)
            for lang, idx, gold, reply, ended in replies]
    require(not suite and book_bench.totals(rows) == r["book_cognition_v2"], "book scores")
    r["letters"] = [sum(x["format_ok"] and x["choice"] == c for x in rows) for c in "AB"]
    require(sum(r["letters"]) == r["book_cognition_v2"]["format_ok"], "book format")
    return r


def pairing(r):
    e, = r["epochs"]
    return (e["packed"], e["targets"], [w["tokens"] for w in e["windows"]], r["schedule"], r["chat"])


def audit(root):
    items = bench.items()
    _, cases = book_cases.load()
    require(digest([asdict(i) for i in cases]) == BOOK_CASES, "book prompts")
    runs = {}
    for seed in SEEDS:
        for size in SIZES:
            for arm in ARMS:
                folder = root / str(seed) / size / arm
                r = runs[size, seed, arm] = read(folder, size, seed, arm, items, cases)
                base = runs[size, seed, "base"]
                require(base["environment"] == r["environment"], "different device or runtime")
                require(pairing(r) == pairing(runs["s", seed, "base"]), f"inputs differ at {folder}")
    cost = json.loads((root / "cost.json").read_bytes())
    jobs = [x for x in cost["rentals"] if x["completed"]]
    require(sorted(x["tasks"] for x in jobs) == sorted([[s+str(k)] for s in SIZES for k in SEEDS]), "leases")
    require(len(jobs) == 3 and all(x["completed"] == x["shipped"] for x in cost["rentals"]),
            "check host changes before interpreting timing")
    require(abs(sum(x["charged_usd"] for x in cost["rentals"]) - cost["charged_usd"]) < .0001, "billing")
    require(0 < cost["charged_usd"] <= 1.50, "budget")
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
        counts = " | ".join(str(passed(runs[size, 0, arm])) for size in SIZES)
        score = f"{sum(x>0 for x in delta)}–{delta.count(0)}–{sum(x<0 for x in delta)}"
        speed = f"{mean(ratios(runs, SIZES, arm, rate)):+.1f}%"
        wall = f"{mean(ratios(runs, SIZES, arm, lambda r: r['wall_s'])):+.1f}%"
        if arm == "base":
            score = speed = wall = "reference"
        lines.append(f"| {LABELS[arm]} | {counts} | {mean(map(passed, group)):.2f} | {score} | "
                     f"{mean(map(accuracy, group)):.2f}% | {mean(accuracy(r, 'probe') for r in group):.2f}% | {speed} | {wall} |")
    return "\n".join(lines)


def compact(runs):
    lines = ["| Decoder | S / 977 | M / 977 | L / 977 | Mean / 977 | Wins vs vg1 / 3 | Warm training targets/s vs vg1 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        counts = " | ".join(str(passed(runs[size, 0, arm])) for size in SIZES)
        counts += f" | {mean(map(passed, sample(runs, SIZES, arm))):.2f}"
        wins = str(sum(v > 0 for v in deltas(runs, SIZES, arm))) if arm != "base" else "—"
        speed = f"{mean(ratios(runs, SIZES, arm, rate)):+.1f}%" if arm != "base" else "—"
        lines.append(f"| {LABELS[arm]} | {counts} | {wins} | {speed} |")
    return "\n".join(lines)


def report(runs, cost):
    lines = ["# Context and cache screen on 0.32.0", "",
             "All 15 runs use one text epoch at LR 0.001 followed by a 5% chat phase.",
             "Within a seed, text batches, chat IDs and loss masks match across variants and sizes.",
             "Each group of five ran on one GPU. All answers were re-scored locally.", "",
             "## Post-chat results", "", summary(runs), "",
             "Each size uses seed 0. The mean gives S, M and L equal weight.",
             "Wins compare benchmark counts with vg1 for the same size and seed.",
             "Timing changes average the three paired percentage differences.",
             "Higher throughput is better. Lower wall time is better.",
             "Valid and probe are exact answer accuracy averaged over six languages."]
    lines.extend(["", "## Paired differences by size", "",
                  "Changes in correct checks relative to vg1. One seed per",
                  "size. The last rows summarize all three sizes. Ukrainian overlaps the wording split.",
                  "Both wins count cases with higher warm throughput and more checks passed.", "",
                  "| Size | Arm | Mean | Median | Outside new wording | Ukrainian | Warm speed | Both wins / runs |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for s in (*SIZES, SIZES):
        for a in ARMS[1:]:
            ds = deltas(runs, s, a)
            speed = ratios(runs, s, a, rate)
            pairs = list(zip(sample(runs, s, a), sample(runs, s, "base"), strict=True))
            new = mean(x["bench"]["by_skill"]["para_new"]["passed"] -
                       y["bench"]["by_skill"]["para_new"]["passed"] for x, y in pairs)
            uk = mean(x["bench"]["by_lang"]["uk"]["passed"] -
                      y["bench"]["by_lang"]["uk"]["passed"] for x, y in pairs)
            wins = sum(d > 0 and v > 0 for d, v in zip(ds, speed, strict=True))
            label = "All" if s == SIZES else s.upper()
            lines.append(f"| {label} | {LABELS[a]} | {mean(ds):+.2f} | {median(ds):+d} | "
                         f"{mean(ds)-new:+.2f} | {uk:+.2f} | {mean(speed):+.1f}% | {wins}/{len(ds)} |")
    lines.extend(["", "## Changes on the same questions", "",
                  "Gains are checks passed only by the candidate, losses only by vg1.",
                  "Net is gains minus losses. Recurring questions and a single seed limit",
                  "what the differences tell us about generalization.", "",
                  "| Size | Candidate | Gains | Losses | Net | Both pass | Both fail |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for s in SIZES:
        base = runs[s, 0, "base"]["successes"]
        for a in ARMS[1:]:
            success = runs[s, 0, a]["successes"]
            lines.append(f"| {s.upper()} | {LABELS[a]} | {len(success-base)} | {len(base-success)} | "
                         f"{len(success)-len(base):+d} | {len(success & base)} | {977-len(success | base)} |")
    lines.extend(["", "## Architecture and KV cache", "",
                  "BF16 KV tensors for one 512-token sequence. The bigram variant also stores one token ID.",
                  "These figures exclude model weights, activations and allocator overhead.", "",
                  "| Size | Decoder | Parameters | FFN widths | KV layers | KV heads | KV MiB |",
                  "|---|---|---:|---|---:|---:|---:|"])
    for s in SIZES:
        for a in ARMS:
            r = runs[s, 0, a]
            g = r["geometry"]
            widths = ", ".join(str(w) for w in sorted(set(g["ffn"])))
            lines.append(f"| {s.upper()} | {LABELS[a]} | {r['parameters']['total']:,} | {widths} | "
                         f"{g['kv_layers']} | {g['kv_heads']} | {r['kv_bytes']/2**20:.1f} |")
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
                  "### Timing variation", "",
                  "Seconds for a window of 100 text updates, excluding the first window and the",
                  "short final window. Percentiles use the observed value at floor(p × count).",
                  "These windows come from the same run. Device load can vary between runs.", "",
                  "| Size | Decoder | Full windows | P10 seconds | P50 seconds | P90 seconds |",
                  "|---|---|---:|---:|---:|---:|"])
    for s in SIZES:
        for a in ARMS:
            windows = runs[s, 0, a]["epochs"][0]["windows"][1:-1]
            times = sorted(w["seconds"] for w in windows)
            qs = " | ".join(f"{times[int(p*len(times))]:.3f}" for p in (.1, .5, .9))
            lines.append(f"| {s.upper()} | {LABELS[a]} | {len(times)} | {qs} |")
    lines.extend(["", "## All paired comparisons", "",
                  "| Size | Seed | Order | Decoder | Passed / 977 | Change | Valid before chat | Valid after chat | Probe after chat | Warm targets/s | Warm vs base | Wall seconds |",
                  "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for s in SIZES:
        for k in SEEDS:
            shift = (k + 2 * SIZES.index(s)) % len(ARMS)
            for i, a in enumerate(ARMS[shift:] + ARMS[:shift], 1):
                r = runs[s, k, a]
                lines.append(f"| {s.upper()} | {k} | {i} | {LABELS[a]} | {passed(r)} | "
                             f"{deltas(runs, s, a)[k]:+d} | {accuracy(r, before=True):.2f}% | "
                             f"{accuracy(r):.2f}% | {accuracy(r, 'probe'):.2f}% | "
                             f"{rate(r):,.0f} | {ratios(runs, s, a, rate)[k]:+.1f}% | {r['wall_s']:.1f} |")
    for title, key in (("Skill", "by_skill"), ("Language", "by_lang")):
        lines.extend(["", f"## {title} breakdown", "", "Mean checks passed per run across S, M and L.", "",
                      f"| {title} | Checks | " + " | ".join(LABELS.values()) + " |", "|---|---:|---:|---:|---:|---:|---:|"])
        for name, row in runs["s", 0, "base"]["bench"][key].items():
            counts = [mean(r["bench"][key][name]["passed"] for r in sample(runs, SIZES, a)) for a in ARMS]
            lines.append(f"| {name} | {row['total']} | " + " | ".join(f"{x:.2f}" for x in counts) + " |")
    ref = runs["s", 0, "base"]["bench"]
    lines.extend(["", "## Robustness checks", "",
                  "Mean counts across the three runs per decoder. The main benchmark scores the first line.",
                  "The final column also requires the model to end the chat turn with the correct token.",
                  "Ukrainian and wording subsets can overlap.", "",
                  f"| Decoder | Ukrainian / {ref['by_lang']['uk']['total']} | New wording / {ref['by_skill']['para_new']['total']} | All other checks / {977-ref['by_skill']['para_new']['total']} | Passed and ended / 977 |",
                  "|---|---:|---:|---:|---:|"])
    for a in ARMS:
        group = sample(runs, SIZES, a)
        uk = mean(r["bench"]["by_lang"]["uk"]["passed"] for r in group)
        new = mean(r["bench"]["by_skill"]["para_new"]["passed"] for r in group)
        lines.append(f"| {LABELS[a]} | {uk:.2f} | {new:.2f} | {mean(map(passed, group))-new:.2f} | "
                     f"{mean(r['passed_ended'] for r in group):.2f} |")
    lines.extend(["", "## Book cognition v2", "",
                  "Mean counts per run on a separate diagnostic. The two-order columns require a correct",
                  "answer with both option orders. Joint requires both orders on both variants",
                  "of an apply/reverse pair. Strict also requires a complete, correctly formatted reply.", "",
                  "| Decoder | Format / 540 | Content / 540 | Strict / 540 | Both orders, content / 270 | Both orders, strict / 270 | Joint, content / 96 | Joint, strict / 96 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for a in ARMS:
        book = [r["book_cognition_v2"] for r in sample(runs, SIZES, a)]
        require(all((b["questions"], b["pairs"]) == (270, 96) for b in book), "book counts")
        keys = ["format_ok", "content_ok", "strict_ok", "both_content", "both_strict", "joint_content", "joint_strict"]
        lines.append(f"| {LABELS[a]} | " + " | ".join(f"{mean(b[k] for b in book):.2f}" for k in keys) + " |")
    lines.extend(["", "### Book scores and choice of letter by size", "",
                  "Same letter counts questions where both orders produced the same valid",
                  "letter even though the correct letter changed. A model always answering A",
                  "can pass 270 of 540 prompts while failing every two-order check.",
                  "A low same-letter count can also result from poorly formatted replies.", "",
                  "| Size | Decoder | Valid A / 540 | Valid B / 540 | Strict / 540 | Same letter / 270 | Both orders, strict / 270 | Joint, content / 96 | Joint, strict / 96 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for s in SIZES:
        for a in ARMS:
            b = runs[s, 0, a]["book_cognition_v2"]
            first, second = runs[s, 0, a]["letters"]
            lines.append(f"| {s.upper()} | {LABELS[a]} | {first} | {second} | {b['strict_ok']} | "
                         f"{b['same_letter']} | {b['both_strict']} | {b['joint_content']} | {b['joint_strict']} |")
    lines.extend(["", "## Input audit", "",
                  "| Seed | Text steps | Text targets | Chat steps | Chat targets | Instruction records | Packed SHA-256 |",
                  "|---:|---:|---:|---:|---:|---:|---|"])
    for k in SEEDS:
        r = runs["s", k, "base"]
        e, c = r["epochs"][0], r["chat"]
        lines.append(f"| {k} | {e['steps']} | {e['targets']:,} | {c['steps']} | {c['tokens']:,} | "
                     f"{c['instructions']['records']} | {e['packed']} |")
    lines.extend(["", f"Vast.ai charged USD {cost['charged_usd']:.3f} for [all rental attempts](results/cost.json).",
                  f"Source revision {runs['s', 0, 'base']['source']}.", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE / "results")
    p.add_argument("--check", action="store_true")
    p.add_argument("--report", type=Path, help="verify the summary table in a separate report")
    args = p.parse_args()
    runs, cost = audit(args.root)
    md = report(runs, cost)
    path = HERE / "RESULTS.md"
    if args.check:
        require(path.read_text(encoding="utf-8") == md, "outdated tables")
    else:
        path.write_text(md, encoding="utf-8", newline="\n")
    if args.report:
        require(compact(runs) in args.report.read_text(encoding="utf-8"), "summary table differs")
    print(compact(runs))
    print(summary(runs))
    for arm in ARMS[1:]:
        print(arm, "mean change", round(mean(deltas(runs, SIZES, arm)), 2),
              "median % warm throughput change", round(median(ratios(runs, SIZES, arm, rate)), 2),
              "mean % wall time change", round(mean(ratios(runs, SIZES, arm, lambda r: r["wall_s"])), 2))
