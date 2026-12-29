"""Audit the 27 completed runs, re-score their answers and produce RESULTS.md."""

import argparse
from copy import deepcopy
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path
from statistics import mean, median

from training import bench, bench_v1

HERE = Path(__file__).parent
ARMS = ("base", "rate", "sat")
SIZES = "sml"
SEEDS = range(3)
SOURCE = "49df8f8300780c62d17484001897789a4c6c1f8c"
DATA = "641aeccc85febd156895bcc234c5da7d6e10acc217926c6eb59822c94013af3b"
BPE = "07dc673950c59ad2fb457e589692bbd2635081e082dae8fe4c5a41dbde2c7091"
CASES = "a1d9f41872deebdcbb6f42120ecdf464e9129bcbd7d5f1f66caddcf65dbd200f"
# Sorted JSON hashes of qwen3-{size}-c-e10.toml at SOURCE, before arm overrides.
CONFIGS = {
    "s": "52827fed7bc1075cf6f91275138a82e493ad044d7c3f33dc1fe972d0ea69a4db",
    "m": "db0e84e5b907a82b396a7c56a2b869ffea370c18734762d0ad70566ddb0e7e41",
    "l": "67b11a09a9cd8e23081dfbe14686068d6d52e789de8bae371e26ef56c9cfa91e",
}


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def verify_config(d):
    arm, size = d["arm"], d["size"]
    cfg = deepcopy(d["cfg"])
    m, t = cfg["model"], cfg["train"]
    require(m.pop("selective_values") is (arm == "sat"), "decoder variant")
    require(t["lr"] == (.001 if arm == "base" else .0012), "peak rate")
    t["lr"] = .001
    require(digest(cfg) == CONFIGS[size], "unexpected recipe change")
    width, layers = m["hidden_size"], m["layers"]
    cap = width * (cfg["data"]["vocab"] + 1) + layers * (
        4 * width**2 + 3 * width * m["ffn"] + 2 * width + 2 * m["head_dim"])
    require(0 <= cap - d["parameters"]["total"] < 24 * width, "parameter budget")


def verify_epochs(d):
    epochs = d["epochs"]
    require(len(epochs) == 10, "missing epoch")
    step = 0
    for i, e in enumerate(epochs, 1):
        require(e["epoch"] == i and len(e["packed"]) == 64, "epoch order or digest")
        start = step
        require(len(e["windows"]) == math.ceil(e["steps"] / 200), "window count")
        for w in e["windows"]:
            step += min(200, e["steps"] - (step - start))
            require(w["step"] == step and math.isfinite(w["loss"]) and w["tokens"] > 0
                    and w["seconds"] > 0, "training window")
        require(step - start == e["steps"], "epoch steps")
        require(e["tokens"] == sum(w["tokens"] for w in e["windows"]), "target count")
        require(math.isclose(sum(w["seconds"] for w in e["windows"]), e["train_s"]), "epoch time")
    require(step == d["steps"], "total steps")
    for row in [*epochs, d["final"]]:
        for split in ("valid/mean", "probe/mean"):
            require(0 <= row[split]["accuracy"] <= 1 and math.isfinite(row[split]["bpc_answers"]), split)


def verify_chat(d, log):
    chat = d["chat"]
    require(chat["lr"] == d["cfg"]["train"]["lr"] * .1, "chat rate")
    require(chat["steps"] == round(.05 * d["steps"]), "chat length")
    require(("refinement" in chat) == (d["size"] == "l"), "instruction phase")
    phases = [chat]
    require(all(r["lr"] == chat["lr"] for r in log if r["step"] <= d["steps"] + chat["steps"]),
            "logged chat rate")
    if "refinement" in chat:
        require(chat["refinement"]["steps"] == 96, "instruction steps")
        phases.append(chat["refinement"])
    step = d["steps"]
    require([r["step"] for r in log] == sorted(set(r["step"] for r in log)), "duplicate chat windows")
    for phase in phases:
        require(phase["tokens"] > 0 and len(phase["ids"]) == len(phase["masks"]) == 64, "chat inputs")
        step += phase["steps"]
        last, = [r for r in log if r["step"] == step]
        require(last["tokens"] == phase["tokens"], "chat target count")
    require(all(math.isfinite(r["loss"]) and r["phase"] == "chat" for r in log), "chat loss")


def verify_pairs(a, b):
    for x, y in zip(a["epochs"], b["epochs"], strict=True):
        for k in ("packed", "steps", "tokens"):
            require(x[k] == y[k], f"epoch {x['epoch']} {k} mismatch")
    for k in ("ids", "masks", "tokens", "steps", "refinement"):
        require(a["chat"].get(k) == b["chat"].get(k), f"chat {k} mismatch")


def read_run(folder, key, items):
    d = json.loads((folder / "metrics.json").read_bytes())
    require(d["complete"] and not d["cpu"] and d["source"] == SOURCE, "unconfirmed run")
    require((d["size"], d["seed"], d["arm"]) == key, "wrong cell")
    require(digest(d["data"]) == DATA and d["tokenizer"] == BPE and d["bench_hash"] == CASES, "inputs")
    verify_config(d)
    verify_epochs(d)
    verify_chat(d, [json.loads(r) for r in (folder / "chat.jsonl").read_bytes().splitlines()])
    raw = json.loads((folder / "answers.json").read_bytes())
    require(len(raw["answers"]) == len(raw["ended"]) == len(items), "answer count")
    scores = bench_v1.score(items, raw["answers"], raw["ended"])
    require(dict(bench.totals(scores), ended=sum(raw["ended"])) == d["bench"], "benchmark totals")
    return d


def frozen_items():
    items = json.loads((HERE / "cases.json").read_bytes())
    require(len(items) == 977 and digest(items) == CASES, "frozen checks")
    return items


def audit():
    items = frozen_items()
    runs = {}
    for size, seed, arm in itertools.product(SIZES, SEEDS, ARMS):
        key = size, seed, arm
        folder = HERE / "results" / f"{size}{seed}-{arm}"
        try:
            d = runs[key] = read_run(folder, key, items)
            verify_pairs(runs[size, seed, "base"], d)
        except (KeyError, ValueError, OSError) as exc:
            raise ValueError(f"{folder.name}: {exc}") from exc
    return runs


def valid(d):
    return 100 * d["final"]["valid/mean"]["accuracy"]


def probe(d):
    return 100 * d["final"]["probe/mean"]["accuracy"]


def passed(d):
    return d["bench"]["all"]["passed"]


def hit(d, target):
    steps, seconds = 0, d["setup_s"]
    for e in d["epochs"]:
        steps += e["steps"]
        seconds += e["train_s"]
        if e["valid/mean"]["accuracy"] >= target:
            return steps, seconds
    return None


def render(runs):
    lines = ["# Ten text epochs plus chat on 0.26.0", "",
             "All 27 runs passed the input and target checks. Each of the nine matched triples shares",
             "all ten packed text streams, the chat tokens and assistant masks, including L refinement.",
             "The benchmark was re-scored from the saved greedy answers against the frozen cases.", "",
             "## Final quality", "",
             "Each size averages seeds 0–2. All averages give the sizes equal weight.",
             "Valid and probe are six-language mean exact answer percentages in the chat template.",
             "Answer BPC is validation bits per answer character (lower is better).",
             "The last two columns count passed checks and turns ended with the end token.", "",
             "| Size | Arm | Parameters | Valid before chat % | Final valid % | Final probe % | Answer BPC | Passed / 977 | Ended / 977 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]

    def group(arm, size=None):
        return [r for (s, _, a), r in runs.items() if arm == a and (not size or size == s)]

    def avg(rows, metric):
        return mean(metric(r) for r in rows)

    for size in [*SIZES, None]:
        for arm in ARMS:
            rows = group(arm, size)
            params = f"{rows[0]['parameters']['total']:,}" if size else "–"
            pre = mean(r["epochs"][-1]["valid/mean"]["accuracy"] for r in rows)
            bpc = mean(r["final"]["valid/mean"]["bpc_answers"] for r in rows)
            lines.append(f"| {(size or 'all').upper()} | {arm} | {params} | {pre:.2%} | {avg(rows, valid):.2f} | "
                         f"{avg(rows, probe):.2f} | {bpc:.5f} | {avg(rows, passed):.2f} | "
                         f"{mean(r['bench']['ended'] for r in rows):.1f} |")

    lines += ["", "## Paired differences", "", "Positive numbers favor the first arm. W/T/L counts size × seed pairs.",
              "The difference between sat and rate isolates the mixing rule and its parameter compensation.",
              "The rate change includes the proportional change to chat LR.", "",
              "| Contrast | Δ valid (pp) | W/T/L | Δ probe (pp) | W/T/L | Δ passed checks | W/T/L |",
              "|---|---:|---|---:|---|---:|---|"]
    for a, b in (("rate", "base"), ("sat", "base"), ("sat", "rate")):
        row = f"| {a} − {b} |"
        for metric in (valid, probe, passed):
            delta = [metric(x) - metric(y) for x, y in zip(group(a), group(b), strict=True)]
            wins, ties = sum(d > 0 for d in delta), delta.count(0)
            row += f" {mean(delta):+.2f} | {wins}/{ties}/{len(delta)-wins-ties} |"
        lines.append(row)

    lines += ["", "## Validation over time", "", "Mean exact answer percentage before chat, three seeds per size.", "",
              "| Size | Arm | " + " | ".join(f"Epoch {n}" for n in range(1, 11)) + " |", "|---|---|" + "---:|" * 10]
    for size, arm in itertools.product(SIZES, ARMS):
        values = [mean(e["valid/mean"]["accuracy"] for e in es)
                  for es in zip(*(d["epochs"] for d in group(arm, size)), strict=True)]
        lines.append(f"| {size.upper()} | {arm} | " + " | ".join(f"{100*v:.2f}" for v in values) + " |")

    lines += ["", "## Time to the same validation accuracy", "",
              "Each row counts the seeds reaching the threshold before chat. Medians use only those hits.",
              "The clock sums setup and text update windows through the first qualifying epoch, including",
              "compilation. It excludes per-epoch packing and evaluation, which were timed only in total.",
              "Host speeds vary. All three arms used the same compiler policy.", "",
              "| Size | Arm | Target | Hits / 3 | Median updates | Median setup + updates (min) |",
              "|---|---|---:|---:|---:|---:|"]
    for size, target, arm in itertools.product(SIZES, (.75, .80, .90), ARMS):
        hits = [h for r in group(arm, size) if (h := hit(r, target))]
        updates = f"{median(h[0] for h in hits):,.0f}" if hits else "–"
        minutes = f"{median(h[1] for h in hits)/60:.1f}" if hits else "–"
        lines.append(f"| {size.upper()} | {arm} | {target:.0%} | {len(hits)} | {updates} | {minutes} |")

    lines += ["", "## Individual runs and compute", "",
              "Thresholds show the first end-of-epoch text update reaching the stated validation accuracy.",
              "A dash means it was never reached. Best is the highest pre-chat validation percentage.",
              "Total updates include chat and refinement. Wall time includes setup, training and evaluation,",
              "excluding provisioning. Hosts differ, so use the paired speed screen in #488 for compiler effects.", "",
              "| Run | 60% | 70% | 75% | 90% | Best % | Total updates | Final valid % | Probe % | Passed / 977 | Wall min |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (size, seed, arm), d in runs.items():
        name = f"{size}{seed}-{arm}"
        best = max(e["valid/mean"]["accuracy"] for e in d["epochs"])
        steps = d["steps"] + d["chat"]["steps"] + d["chat"].get("refinement", {}).get("steps", 0)
        hits = " | ".join(str(h[0]) if (h := hit(d, t)) else "–" for t in (.6, .7, .75, .9))
        lines.append(f"| [{name}](results/{name}/metrics.json) | {hits} | {100*best:.2f} | {steps} | "
                     f"{valid(d):.2f} | {probe(d):.2f} | {passed(d)} | {d['wall_s']/60:.1f} |")

    for key, title in (("by_skill", "skill"), ("by_lang", "language")):
        lines += ["", f"## Benchmark by {title}", "", "Mean checks passed per run across S/M/L and all seeds.",
                  "Small categories are descriptive. No minimum per-skill mastery is inferred.", "",
                  f"| {title.title()} | Checks | base | rate | sat | rate − base | sat − base | sat − rate |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for k, entry in sorted(group("base")[0]["bench"][key].items()):
            x, y, z = [mean(d["bench"][key][k]["passed"] for d in group(arm)) for arm in ARMS]
            lines.append(f"| {k} | {entry['total']} | {x:.2f} | {y:.2f} | {z:.2f} | "
                         f"{y-x:+.2f} | {z-x:+.2f} | {z-y:+.2f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = HERE / "RESULTS.md"
    report = render(audit())
    if args.check:
        require(output.read_text(encoding="utf-8") == report, "stale RESULTS.md")
    else:
        output.write_text(report, encoding="utf-8", newline="\n")
    print("Verified 27 runs and 26,379 benchmark answers.")
