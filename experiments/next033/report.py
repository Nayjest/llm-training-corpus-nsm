"""Audit only completed trials and compare with the frozen 0.33.0 vg2 runs."""
import argparse
from dataclasses import asdict
from pathlib import Path
from statistics import median, mean

from experiments.decoder033 import audit as previous
from experiments.decoder033.audit import check, digest, dump, SIZES
from training import bench, book_cases, common
from .concept_delta import operations, grouped

HERE = Path(__file__).parent
RESULTS = HERE / "results"
BASE = "vg2"
ARMS = ("mtp", "repeat", "rope50", "rope75")
NAMES = {"vg2": "vg2", "mtp": "Predict two tokens", "repeat": "Repeat middle pair",
         "rope50": "50% RoPE", "rope75": "75% RoPE"}
SOURCE = "ddc7d3d65348ef2e154eed569971084f5289270a"
EQUAL = ("seed","release","steps","chat_steps","targets","parameters","config","dataset_hash",
         "input_files","rotation","books","training_log","tokenizer","prompts","torch","transformers","activation")


def collect(repo):
    for arm in ARMS:
        for size in SIZES:
            paths = list((repo/"training/runs").glob(f"*_qwen3-{size}-c-e10-*-vg2-{arm}x033_d0.33.0_s0"))
            if not paths:
                continue
            path, = paths
            out = path/"eval/d0.33.0"
            if not (out/"scores.json").exists():
                continue
            previous.collect(repo, size, arm, results=RESULTS, source=SOURCE, study=arm)
            if (out/"speed.json").exists():
                dump(RESULTS/"speed.json", common.read_json(out/"speed.json"))


def audit(partial=False):
    items = bench.items()
    access = common.read_json(previous.HERE/"access.json")
    _, cases = book_cases.load()
    check(digest(items) == previous.CHAT and digest(access) == previous.CONCEPTS
          and digest([asdict(x) for x in cases]) == previous.BOOKS, "benchmark version")
    runs = {}
    for size, chat, concepts in zip(SIZES, (382,406,435), (164,198,219), strict=True):
        base = runs[size, BASE] = previous.read(size, BASE, items, access, cases)
        check((base["correct"],base["concepts"]) == (chat,concepts), "vg2 reference")
        for arm in ARMS:
            if partial and not (RESULTS/size/arm/"run.json").exists():
                continue
            row = runs[size,arm] = previous.read(size,arm,items,access,cases,results=RESULTS,source=SOURCE)
            for key in EQUAL:
                check(row[key] == base[key], f"{size}/{arm} differs in {key}")
            check(f"-vg2-{arm}x033_d0.33.0_s0" in row["run"], "arm tag")
    return runs


def decision(runs):
    if any((s,a) not in runs for s in SIZES for a in ARMS):
        return None
    scores = {a: sum(runs[s,a]["correct"] for s in SIZES) for a in (BASE, *ARMS)}
    if max(scores.values()) == scores[BASE]:
        return BASE
    return ", ".join(a for a in ARMS if scores[a] == max(scores.values()))


def table(runs, key, checks):
    rows = [f"| Variant | S / {checks} | M / {checks} | L / {checks} | Mean / {checks} | Mean change vs vg2 |",
            "|---|---:|---:|---:|---:|---:|"]
    base = mean(runs[s,BASE][key] for s in SIZES)
    for arm in (BASE,*ARMS):
        values = [runs.get((s,arm),{}).get(key) for s in SIZES]
        stats = ["—","—"]
        if None not in values:
            stats = [f"{mean(values):.2f}", f"{mean(values)-base:+.2f}"]
        cells = [NAMES[arm], *["—" if v is None else str(v) for v in values], *stats]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def speed_table(speed):
    rows = ["| FFN size | vg1 vs vg2 | Tanh vs vg2 | Fused vs vg2 | Eager vs vg2 | vg2 time (ms) |",
            "|---|---:|---:|---:|---:|---:|"]
    for s in SIZES:
        v = speed["results"][s]
        obs = v["rounds_ms"]
        check(len(obs)==10 and all(t>0 for row in obs for t in row.values()), "speed rounds")
        check(max(x for diffs in v["relative_l2_vs_eager"].values() for x in diffs.values()) <= .02,
              "kernel discrepancy")
        cells = [s.upper()]
        for a in ("vg1", "tanh", "fused", "eager"):
            delta = median(100*(row[a]/row["vg2"]-1) for row in obs)
            check(abs(delta - v["summary"][a]["paired_time_change_pct"])<1e-6, "timing")
            cells.append(f"{delta:+.2f}%")
        rows.append("| " + " | ".join(cells) + f" | {median(x['vg2'] for x in obs):.4f} |")
    return "\n".join(rows)


def report(runs):
    winner = decision(runs)
    choice = "The comparison is incomplete." if not winner else f"**Highest mean on general chat — {winner}.**"
    lines = ["# GEGLU follow-up on 0.33.0", "", choice, "",
             "The selection metric is the mean number of correct answers on 977 chat",
             "prompts with equal weight for S, M and L. The reference wins a tie.",
             "Each cell uses one final checkpoint after ten epochs and chat, seed 0.",
             "The concept test, book tests and timing are separate diagnostics.",
             "", "## General chat on benchmark 1.0.0", "", table(runs,"correct",977), "",
             "## Concept recall", "", table(runs,"concepts",882), "",
             "## Answers that changed", "",
             "Gains and losses count individual questions relative to vg2. New wording",
             "and Ukrainian are subsets of general chat and can overlap.", "",
             "| Size | Variant | Chat gained | Chat lost | Concepts gained | Concepts lost | Ukrainian change / 233 | New wording change / 240 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for (s,a),r in runs.items():
        base = runs[s,BASE]
        if a==BASE:
            continue
        vals = [s.upper(),NAMES[a]]
        for k in ("passed","concept_hits"):
            vals += [str(len(r[k]-base[k])), str(len(base[k]-r[k]))]
        for k,sub in (("by_lang","uk"),("by_skill","para_new")):
            vals += [f"{r['chat'][k][sub]['passed']-base['chat'][k][sub]['passed']:+d}"]
        lines.append("| " + " | ".join(vals) + " |")
    groups = grouped(operations(common.read_json(previous.HERE/"access.json"), common.CHECKPOINTS/"_access"))
    lines += ["", "## L concept diagnostics", "",
              "The [vg1 to vg2 analysis](CONCEPTS.md) identified these operations.",
              "The seven rows partition the 882 concept questions. Values are exact matches.", "",
              "| Operation | Questions | vg2 | MTP | Repeat | 50% RoPE | 75% RoPE |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for field,label in (("verify","Verify"),("unknown","Unknown"),("multiply","Count body parts"),
                        ("property","Retrieve a property"),("context","Complete a word in context"),
                        ("compare","Compare"),("other","Other")):
        ids = set(groups[field])
        vals=[str(len(runs["l",a]["concept_hits"] & ids)) if ("l",a) in runs else "—" for a in (BASE,*ARMS)]
        lines.append(f"| {label} | {len(ids)} | " + " | ".join(vals) + " |")
    if winner:
        for group,label in (("by_skill","Skill"),("by_lang","Language")):
            lines += ["",f"## {label} changes on general chat", "",
                      "Mean change in correct answers relative to vg2 across the three sizes.", "",
                      f"| {label} | Questions | MTP | Repeat | 50% RoPE | 75% RoPE |",
                      "|---|---:|---:|---:|---:|---:|"]
            for key,entry in runs["s",BASE]["chat"][group].items():
                vals = []
                for a in ARMS:
                    delta=mean(runs[s,a]["chat"][group][key]["passed"]-runs[s,BASE]["chat"][group][key]["passed"]
                               for s in SIZES)
                    vals.append(f"{delta:+.2f}")
                lines.append(f"| {key} | {entry['total']} | " + " | ".join(vals) + " |")
    lines += ["","## Book cognition v2","",
              "Both orders require correct content when the two choices swap places.",
              "The last column also requires correct answers to the reverse condition.", "",
              "| Size | Variant | Content / 540 | Both orders / 270 | Joint / 96 |",
              "|---|---|---:|---:|---:|"]
    for (s,a),r in runs.items():
        b=r["book_scores"]
        lines.append(f"| {s.upper()} | {NAMES[a]} | {b['content_ok']} | {b['both_content']} | {b['joint_content']} |")
    lines += ["","## Training time", "",
              "Each row used a separate rental. Host differences can affect training time.",
              "Timing covers text and chat training, excluding pauses for evaluation and saving.", "",
              "| Size | Variant | Parameters | GPU | Training seconds | Time vs vg2 | Targets/s |",
              "|---|---|---:|---|---:|---:|---:|"]
    for (s,a),r in runs.items():
        t=r["train_seconds"]
        delta=100*(t/runs[s,BASE]["train_seconds"]-1)
        lines.append(f"| {s.upper()} | {NAMES[a]} | {r['parameters']:,} | {r['gpu']} | {t} | {delta:+.1f}% | {r['targets_per_second']:,} |")
    if (RESULTS/"speed.json").exists():
        timing=common.read_json(RESULTS/"speed.json")
        lines+=["","## Paired feed-forward timings","",f"One {timing['gpu']} for all variants. Negative percentages indicate a reduction",
                "relative to compiled exact GEGLU. Each timing includes forward and backward",
                "for one FFN block. Attention, optimizer steps and the rest of the model are excluded.",
                "",speed_table(timing),"","See [method](SPEED.md) and [rounds](results/speed.json)."]
    if all((HERE/"benchmark2"/s/(a+".json")).is_file() for a in (BASE,*ARMS) for s in SIZES):
        from .fresh import section
        lines += ["", *section()]
    lines += ["", "## Audit", "",
              "Within each size, input file, rotation, book schedule, tokenizer and training trace",
              "hashes matched the control. The trace covers step, target count, learning rate",
              "and phase. The runs do not preserve every packed token ID. Raw predictions",
              "and normalized summaries are in [results](results) and the [control archive](../decoder033/results).",
              "One seed does not measure variance across initializations."]
    if (RESULTS/"cost.json").exists():
        cost = common.read_json(RESULTS/"cost.json")
        check(round(sum(r["charged_usd"] for r in cost["rentals"]),5)==cost["charged_usd"],"charges")
        lines.extend(["",f"[Vast.ai charges](results/cost.json) totaled USD {cost['charged_usd']:.3f} at {cost['checked_utc']}."])
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect",type=Path)
    parser.add_argument("--partial",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    if args.collect:
        collect(args.collect)
    runs=audit(args.partial)
    md=report(runs)
    if args.check:
        check(md==(HERE/"RESULTS.md").read_text(encoding="utf-8"),"report differs")
    elif not args.partial:
        (HERE/"RESULTS.md").write_text(md, encoding="utf-8",newline="\n")
    print(md[:md.index("## Answers that changed")])
