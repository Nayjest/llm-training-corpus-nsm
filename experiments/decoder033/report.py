"""Generate and validate the decision table without a GPU or a model download."""
import argparse
from pathlib import Path
from statistics import mean

from training import common
from .audit import HERE, RESULTS, SIZES, WEIGHTS, audit, check, decision


def table(runs):
    rows = ["| Size | vg1 chat / 977 | GEGLU chat / 977 | Change | vg1 concepts / 882 | GEGLU concepts / 882 | Change |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for s in (*SIZES, SIZES):
        cells = [s.upper() if len(s)==1 else "Mean"]
        for key in ("correct", "concepts"):
            x, y = [mean(runs[i,arm][key] for i in s) for arm in WEIGHTS]
            if len(s) == 1:
                cells.extend([str(x), str(y), f"{y-x:+d}"])
            else:
                cells.extend([f"{x:.2f}", f"{y:.2f}", f"{y-x:+.2f}"])
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def report(runs, bill):
    picked = decision(runs)
    check(sum(round(x["charged_usd"]*100000) for x in bill["rentals"]) ==
          round(bill["charged_usd"]*100000), "billing totals")
    check(sorted(x["size"] for x in bill["rentals"] if x["completed"]) == list("lms"), "leases")
    lines = ["# GEGLU on 0.33.0", "",
             f"**Use {picked}.** Each size has equal weight. The choice uses the higher",
             "mean count on the general chat benchmark, keeping vg1 in a tie. Concepts,",
             "books and throughput are separate diagnostics. All runs used seed 0.", "",
             table(runs), "",
             "The main score checks the first generated line using the project's scorer.",
             "Concepts require an exact match after trimming whitespace. A single training",
             "seed leaves uncertainty about how well a gain repeats across initializations.", "",
             "## Changes on the same questions", "",
             "Gains are questions answered correctly only by GEGLU. Losses are questions",
             "answered correctly only by vg1. Wording and Ukrainian subsets can overlap.", "",
             "| Size | Chat gained | Chat lost | Concepts gained | Concepts lost | Ukrainian change / 233 | New wording change / 240 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for size in SIZES:
        x, y = (runs[size,v] for v in WEIGHTS)
        vals = [size.upper()]
        for key in ("passed", "concept_hits"):
            vals.extend([str(len(y[key] - x[key])), str(len(x[key] - y[key]))])
        for key, name in (("by_lang","uk"),("by_skill","para_new")):
            vals.append(f"{y['chat'][key][name]['passed']-x['chat'][key][name]['passed']:+d}")
        lines.append("| " + " | ".join(vals) + " |")
    for key, label in (("by_skill", "Skill"), ("by_lang", "Language")):
        lines.extend(["", f"## {label} breakdown", "",
                      f"| {label} | Checks | vg1 S | GEGLU S | vg1 M | GEGLU M | vg1 L | GEGLU L | Mean change |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for name, row in runs["s","vg1"]["chat"][key].items():
            counts = [runs[s,a]["chat"][key][name]["passed"] for s in SIZES for a in WEIGHTS]
            lines.append(f"| {name} | {row['total']} | " + " | ".join(map(str,counts)) +
                         f" | {mean(counts[1::2])-mean(counts[::2]):+.2f} |")
    concepts = common.read_json(HERE / "access.json")
    lines.extend(["", "## Concept recall", "",
                  "The two split rows and the language rows each partition the same 882 prompts.", "",
                  "| Subset | Checks | vg1 S | GEGLU S | vg1 M | GEGLU M | vg1 L | GEGLU L |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for field in ("split", "lang"):
        for name in sorted({q[field] for q in concepts}):
            ids = {i for i, q in enumerate(concepts) if q[field] == name}
            counts = [len(ids & runs[s, a]["concept_hits"]) for s in SIZES for a in WEIGHTS]
            lines.append(f"| {name} | {len(ids)} | " + " | ".join(map(str, counts)) + " |")
    lines.extend(["","## Book cognition v2", "",
                  "These are the trainer's final live scores for both arms. A separate reload",
                  "and evaluation can produce slightly different completions. Both orders",
                  "require correct content twice. Joint also requires both conditions of an",
                  "apply/reverse pair. Either a correct letter or the correct text can pass.", "",
                  "| Size | Decoder | Format / 540 | Content / 540 | Same letter / 270 | Both orders / 270 | Joint / 96 |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for s in SIZES:
        for a in WEIGHTS:
            b = runs[s,a]["book_scores"]
            lines.append(f"| {s.upper()} | {a} | {b['format_ok']} | {b['content_ok']} | {b['same_letter']} | "
                         f"{b['both_content']} | {b['joint_content']} |")
    lines.extend(["","## Training","",
                  "Runs used different GPU rentals. The trainer's average targets per second",
                  "includes text and assistant targets. Timing cannot isolate an activation's",
                  "effect on throughput. Valid and probe measure exact answers in chat format.", "",
                  "| Size | Decoder | Parameters | GPU | Training seconds | Targets/s | Valid | Probe |",
                  "|---|---|---:|---|---:|---:|---:|---:|"])
    for s in SIZES:
        for a in WEIGHTS:
            r=runs[s,a]
            lines.append(f"| {s.upper()} | {a} | {r['parameters']:,} | {r['gpu']} | {r['train_seconds']} | "
                         f"{r['targets_per_second']:,} | {r['chat_valid']:.2%} | {r['chat_probe']:.2%} |")
    lines.extend(["","## Audit", "",
                  "All six runs used 29,784 text updates, 1,489 chat updates and 434,965,908",
                  "targets. Within each size, input file, access rotation, book schedule and",
                  "tokenizer hashes, parameter counts, normalized recipes, and the logged",
                  "steps, target counts and learning rates matched. The controls did not save",
                  "all packed token IDs, so the comparison cannot prove byte-level input identity.", "",
                  "The [evidence](results) includes the scored outputs and summaries for each model.",
                  "The checks re-score 5,862 chat answers, 5,292 concept answers and 3,240 book answers.", "",
                  f"[Rental charges](results/cost.json) totaled USD {bill['charged_usd']:.3f} at {bill['checked_utc']}.",
                  "The control models were already trained.", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--summary", type=Path)
    args = p.parse_args()
    runs = audit()
    md = report(runs, common.read_json(RESULTS/"cost.json"))
    path = HERE/"RESULTS.md"
    if args.check:
        check(path.read_text(encoding="utf-8") == md, "archived report differs")
    else:
        path.write_text(md, encoding="utf-8", newline="\n")
    if args.summary:
        check(table(runs) in args.summary.read_text(encoding="utf-8"), "summary differs")
    print(table(runs))
    print("Decision:", decision(runs))
