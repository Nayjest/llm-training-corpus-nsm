"""Re-score the 0.31.1 screen from saved greedy completions and audit each pairing."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median

from training import bench, book_bench, book_cases

HERE = Path(__file__).parent
ARMS = ("base", "deep", "wide", "geglu", "relu2")
LABELS = dict(base="vg1", deep="Deeper", wide="Wider", geglu="GEGLU", relu2="Squared ReLU")
SIZES = "sml"
SEEDS = range(3)
SOURCE = "436e1a2c15704c3ca7fcbbd012ee6d11d865e27a"
CASES = "a1d9f41872deebdcbb6f42120ecdf464e9129bcbd7d5f1f66caddcf65dbd200f"
BOOK_CASES = "dd76c737538d4cf4c482799e943f0fbec37312d4a38b878d8a8cafe110c48dbf"
DATA = "db57a1da8d33103d095dc40aaed0ab1297233b2e03e5583f781261feaaa05f0b"
BOOKS = "4b314bd91308a1922cc7b3c4d91ad3107d56dffebf7f3215ac7482cd2e5f297a"
BPE = "c77e500ca086ed8986a72f3c63307dd777205a1089a93330f1c1bc99ccafd329"
CONFIGS = {
    "s": "056d83c89fdd0ff00b1f6a046a54af6396863840fabeb5a87d88d63e0fd67557",
    "m": "40b03c765e83b57d0b04b6920f3a1f23037a0a8005da2e62e4239e8546d0ff0f",
    "l": "cbbd07e843a89aafa42697eb8430fb876a710ce8ce3fefa2af757a2876f7d60e",
}
PARAMETERS = {
    "s": (8914183, 8911502, 8913284, 8914183, 8914183),
    "m": (17299847, 17295947, 17296709, 17299847, 17299847),
    "l": (36310793, 36310284, 36303431, 36310793, 36310793),
}
DEPTHS = {"s": (8, 15, 5), "m": (8, 12, 6), "l": (10, 13, 8)}
# Same recipe and seed from the previous 0.31.1 screen. Used only for repeatability.
EARLIER = {"s": (253, 293, 273), "m": (291, 286, 294), "l": (306, 320, 310)}
CHAT = (
    "9c2f61d9ddb957e5a86e05397049d6c555859b1693b572ede588119fdaec23fa",
    "a3d813632f3964681fe4b1b88dab6daf0ab012371fbdaaf20694d3db612d9d5b",
    "abb1d533f40aa502505e622ee18e27fd32a3c2af264b74ddfadd07f4bc0e82af",
)
PACKED = (
    (2673, 38050091, "6cc7643fc997692adb6436c19fd3f63ce43b941744cfdadee9e2bfd0966b5733"),
    (2675, 38073442, "fa5badb62814071256bdfab04693432916db5380ec555729c682af79867b2588"),
    (2674, 38059716, "15cf63a41c7accaaf95f16d4782a08acdfaa7c48c967f483ce368e5c2c1e6cef"),
)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(folder, size, seed, arm, items, cases):
    r = json.loads((folder / "metrics.json").read_bytes())
    require(r["complete"] and not r["cpu"] and r["compiled"] and r["source"] == SOURCE, "source")
    require((r["arm"], r["seed"]) == (arm, seed) and digest(r["cfg"]) == CONFIGS[size], "cell")
    require(digest(r["data"]) == DATA and digest(r["books"]) == BOOKS and r["bpe"] == BPE, "inputs")
    require(r["bench_hash"] == CASES == digest(items), "benchmark")
    m = r["cfg"]["model"]
    w, n = m["hidden_size"], m["layers"]
    cap = w * 8193 + n * (4*w*w + 3*w*m["ffn"] + 2*w + 2*m["head_dim"])
    require(cap == r["ceiling"] and r["parameters"]["total"] == PARAMETERS[size][ARMS.index(arm)] <= PARAMETERS[size][0] <= cap, "parameter budget")
    g = r["geometry"]
    idx = ARMS.index(arm) if arm in ("deep", "wide") else 0
    d = w + (0, -64, 64)[idx]
    depth = DEPTHS[size][idx]
    require(g["width"] == d and g["head_dim"] == 64 and g["heads"] * 64 == d, "attention shape")
    require(g["layers"] == depth == len(g["ffn"]) and r["baseline"] == PARAMETERS[size][0], "depth")
    require(g["activation"] == (arm if arm in ("geglu", "relu2") else "swiglu"), "activation")
    matrices = 2 if arm == "relu2" else 3
    count = 8193*d + depth*(4*d*d + 2*d + 128 + d*g["heads"]) + depth - 1 + matrices*d*sum(g["ffn"])
    require(count == r["parameters"]["total"] and r["parameters"]["embedding"] == d*8192, "geometry")
    e, = r["epochs"]
    require(e["steps"] == r["steps"] and (e["steps"], e["targets"], e["packed"]) == PACKED[seed],
            "text epoch differs from CPU replay")
    windows = e["windows"]
    require(len(windows) == math.ceil(e["steps"]/100), "window count")
    for j, window in enumerate(windows, 1):
        require(window["step"] == min(j*100, e["steps"]) and math.isfinite(window["loss"])
                and window["tokens"] > 0 and 0 < window["seconds"] < r["wall_s"], "text window")
    require(sum(x["tokens"] for x in windows) == e["targets"] and e["peak_allocated"] > 0, "targets")
    require(sum(x["seconds"] for x in windows) < r["wall_s"] < math.inf, "timing")
    c = r["chat"]
    require(digest(c) == CHAT[seed], "chat stream differs from the earlier 0.31.1 screen")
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
    r["passed_ended"] = sum(row["passed"] and row["ended"] for row in rows)
    replies = json.loads((folder / "book_replies.json").read_bytes())
    suite = {(i.lang, i.case_id, g): i for i in cases for g in "AB"}
    require(len(replies) == len(suite) == 540, "book prompt count")
    rows = [book_bench.response(suite.pop((lang, idx, gold)), gold, reply, ended)
            for lang, idx, gold, reply, ended in replies]
    require(not suite and book_bench.totals(rows) == r["book_cognition_v2"], "book scores")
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
                require(r["geometry"] == runs[size, 0, arm]["geometry"], "geometry changed between seeds")
                if arm in ("geglu", "relu2"):
                    ref = base["geometry"]["ffn"]
                    require(r["geometry"]["ffn"] == ([f*3//2 for f in ref] if arm == "relu2" else ref),
                            "unexpected FFN width")
                require(pairing(r) == pairing(runs["s", seed, "base"]), f"inputs differ at {folder}")
                require(r["parameters"] == runs[size, 0, arm]["parameters"], "shape drift")
    require(len({runs["s", seed, "base"]["epochs"][0]["packed"] for seed in SEEDS}) == 3, "seed reuse")
    cost = json.loads((root / "cost.json").read_bytes())
    jobs = [x for x in cost["rentals"] if x["completed"]]
    require(sorted(x["tasks"] for x in jobs) == sorted([[s+str(k)] for s in SIZES for k in SEEDS]), "leases")
    require(len(jobs) == 9 and all(x["completed"] == x["shipped"] for x in cost["rentals"]),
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
        counts = " | ".join(f"{mean(map(passed, sample(runs, size, arm))):.2f}" for size in SIZES)
        score = f"{sum(x>0 for x in delta)}–{delta.count(0)}–{sum(x<0 for x in delta)}"
        speed = f"{mean(ratios(runs, SIZES, arm, rate)):+.1f}%"
        wall = f"{mean(ratios(runs, SIZES, arm, lambda r: r['wall_s'])):+.1f}%"
        if arm == "base":
            score = speed = wall = "reference"
        lines.append(f"| {LABELS[arm]} | {counts} | {mean(map(passed, group)):.2f} | {score} | "
                     f"{mean(map(accuracy, group)):.2f}% | {mean(accuracy(r, 'probe') for r in group):.2f}% | {speed} | {wall} |")
    return "\n".join(lines)


def compact(runs):
    lines = ["| Decoder | S / 977 | M / 977 | L / 977 | Mean / 977 | Wins vs vg1 / 9 | Warm training targets/s vs vg1 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        counts = " | ".join(f"{mean(map(passed, sample(runs, size, arm))):.2f}" for size in (*SIZES, SIZES))
        wins = str(sum(v > 0 for v in deltas(runs, SIZES, arm))) if arm != "base" else "—"
        speed = f"{mean(ratios(runs, SIZES, arm, rate)):+.1f}%" if arm != "base" else "—"
        lines.append(f"| {LABELS[arm]} | {counts} | {wins} | {speed} |")
    return "\n".join(lines)


def report(runs, cost):
    lines = ["# Depth, width and FFN screen on 0.31.1", "",
             "All 45 runs use one text epoch at LR 0.001 followed by a 5% chat phase.",
             "Within a seed, text batches, chat IDs and loss masks match across variants and sizes.",
             "Each group of five ran on one GPU. All answers were re-scored locally.", "",
             "## Post-chat results", "", summary(runs), "",
             "Each size averages seeds 0–2. Overall means give the nine groups equal weight.",
             "Wins compare benchmark counts with vg1 for the same size and seed.",
             "Timing changes average the nine paired percentage differences.",
             "Higher throughput is better. Lower wall time is better.",
             "Valid and probe are exact answer accuracy averaged over six languages.", "",
             "## Sensitivity to the seed", "",
             "Mean change in checks passed against vg1. Each seed column averages",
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
    lines.extend(["", "## Paired differences by size", "",
                  "Changes in correct checks relative to vg1. Report the mean change across each",
                  "size's three seeds and across all nine runs. Ukrainian overlaps the wording split.",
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
    lines.extend(["", "## Repeating the control", "",
                  "These vg1 runs have identical packed text, chat IDs and loss masks to the",
                  "[earlier screen](https://github.com/Nayjest/llm-training-corpus-nsm/blob/f946d50703ed23eb1b981cdfd5d8ed30eb25ac8a/experiments/trio/RESULTS.md).",
                  "The runs can differ in hardware and numerical execution. Only the fresh control",
                  "on the same GPU is used for the paired comparisons above.", "",
                  "| Size | Seed | Earlier vg1 / 977 | Current vg1 / 977 | Difference |",
                  "|---|---:|---:|---:|---:|"])
    differences = []
    for s in SIZES:
        for k in SEEDS:
            previous = EARLIER[s][k]
            now = passed(runs[s, k, "base"])
            differences.append(now - previous)
            lines.append(f"| {s.upper()} | {k} | {previous} | {now} | {now-previous:+d} |")
    lines.extend(["", f"The mean absolute change was {mean(map(abs, differences)):.2f} checks per run.",
                  f"The mean signed change was {mean(differences):+.2f}.", "",
                  "## Architecture and parameter counts", "",
                  "The final FFN width can differ to pay for attention gates. Counts include the tied embeddings.", "",
                  "| Size | Decoder | Layers | Width | Heads | FFN widths | Embedding weights | Total |",
                  "|---|---|---:|---:|---:|---|---:|---:|"])
    for s in SIZES:
        for a in ARMS:
            r = runs[s, 0, a]
            g = r["geometry"]
            widths = ", ".join(str(w) for w in sorted(set(g["ffn"])))
            lines.append(f"| {s.upper()} | {LABELS[a]} | {g['layers']} | {g['width']} | {g['heads']} | "
                         f"{widths} | {r['parameters']['embedding']:,} | {r['parameters']['total']:,} |")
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
                  "Mean counts across the nine runs per decoder. The main benchmark scores the first line.",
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
    lines.extend(["", "## Input audit", "",
                  "| Seed | Text steps | Text targets | Chat steps | Chat targets | Instruction records | Packed SHA-256 |",
                  "|---:|---:|---:|---:|---:|---:|---|"])
    for k in SEEDS:
        r = runs["s", k, "base"]
        e, c = r["epochs"][0], r["chat"]
        lines.append(f"| {k} | {e['steps']} | {e['targets']:,} | {c['steps']} | {c['tokens']:,} | "
                     f"{c['instructions']['records']} | {e['packed']} |")
    lines.extend(["", f"Vast.ai charged USD {cost['charged_usd']:.3f} for [all rental attempts](results/cost.json).",
                  f"Source revision {SOURCE}.", ""])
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
