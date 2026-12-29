"""Rebuild the paired tables. With --runs, also check the original six run folders."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.json"


def collect(root):
    from training import book_bench, book_cases, common

    cases = {(c.lang, c.case_id): c for c in book_cases.load()[1]}
    rows, prompts = [], {}
    for folder in sorted(root.glob("*_qwen3-s-books-prose-mixed*-vg1-pr515_d0.30.0_s?")):
        run = common.read_json(folder / "run.json")
        ev = folder / "eval/d0.30.0"
        s = common.read_json(ev / "summary.json")
        cfg, b = run["config"], run["dataset"]["books"]
        assert run["status"] == "done" and run["id"] == folder.name and s["model"] == "final"
        assert common.decoder(run) == ("value_gated", 1) and cfg["train"]["epochs"] == 10
        assert not cfg["books"]["question_share"] and not cfg["books"]["chat_questions"]
        assert run["dataset"]["version"] == "0.30.0" and not run["git"]["dirty"]
        for key in ("bench", "bench_chat"):
            answers = common.read_jsonl(ev / (key + ".jsonl"))
            questions = [(r["id"], r["lang"], r["question"]) for r in answers]
            assert prompts.setdefault(key, questions) == questions and len(answers) == 977
            assert sum(r["passed"] for r in answers) == s[key]["all"]["passed"]
        cog = s["book_cognition_v2"]
        with gzip.open(ev / "book_cognition_v2.jsonl.gz", "rt", encoding="utf-8") as f:
            raw = [json.loads(line) for line in f]
        for r in raw:
            case = cases[r["lang"], r["case_id"]]
            scored = book_bench.response(case, r["gold"], r["reply"], r["ended"])
            assert all(r[k] == v for k, v in scored.items())
        assert all(cog[k] == v for k, v in book_bench.report(raw).items())
        eligible = sum(x["usable"] - x["held"] for x in b["languages"].values()) - b["removed_duplicates"]
        rows.append(dict(run=folder.name, commit=run["git"]["commit"], seed=run["seed"],
                         minimum=cfg["books"].get("min_passes", 0), full_passes=b.get("full_passes", 0),
                         tokenizer=run["tokenizer"]["tokenizer_sha256"], suite=cog["suite_sha256"],
                         manifest=b["manifest_sha256"], held=b["held_sha256"],
                         eligible=eligible, unique=b["unique"], nsm=b["nsm_targets"], share=b["share"],
                         main=run["steps"], chat=run["chat_steps"], bench=s["bench"]["all"]["passed"],
                         bench_chat=s["bench_chat"]["all"]["passed"], cognition=cog["all"],
                         perplexity=s["books"]["held"]["all"]["perplexity"],
                         valid=s["results"]["valid/mean"]["accuracy"], probe=s["results"]["probe/mean"]["accuracy"],
                         valid_chat=s["results_chat"]["valid/mean"]["accuracy"],
                         probe_chat=s["results_chat"]["probe/mean"]["accuracy"]))
    return sorted(rows, key=lambda r: (r["minimum"], r["seed"]))


def tables(rows):
    assert [(r["minimum"], r["seed"]) for r in rows] == [(a, i) for a in range(2) for i in range(3)]
    for k in ("commit", "tokenizer", "suite", "manifest", "held", "eligible"):
        assert len({r[k] for r in rows}) == 1, k
    arms = rows[:3], rows[3:]
    for base, full in zip(*arms, strict=True):
        assert base["nsm"] == full["nsm"]
        assert full["full_passes"] == 1 and base["unique"] < full["unique"] == full["eligible"]
    yield "| Minimum | Seed | NSM targets | Unique passages | Main + chat steps | Chat / 977 | Corpus / 977 | Content / 540 |"
    yield "|---:|---:|---:|---:|---:|---:|---:|---:|"
    for r in rows:
        yield (f"| {r['minimum']} | {r['seed']} | {r['nsm']:,} | {r['unique']:,} | {r['main']:,} + {r['chat']:,} "
               f"| {r['bench_chat']} | {r['bench']} | {r['cognition']['content_ok']} |")
    yield ""
    yield "| Final measure | Sample | Full pass |"
    yield "|---|---:|---:|"
    for label, fn in [
        ("All updates", lambda a: f"{sum(r['main'] + r['chat'] for r in a):,}"),
        ("Mean book share", lambda a: f"{mean(r['share'] for r in a):.2%}"),
        ("Chat bench", lambda a: f"{sum(r['bench_chat'] for r in a):,} / 2,931"),
        ("Corpus bench", lambda a: f"{sum(r['bench'] for r in a):,} / 2,931"),
        ("Mean held-out book perplexity", lambda a: f"{mean(r['perplexity'] for r in a):.2f}"),
    ]:
        yield f"| {label} | {fn(arms[0])} | {fn(arms[1])} |"
    for key in ("valid", "probe", "valid_chat", "probe_chat"):
        cells = [f"{mean(r[key] for r in a):.2%}" for a in arms]
        yield f"| NSM {key} | {cells[0]} | {cells[1]} |"
    for label, key, total in [
        ("Correct content", "content_ok", "prompts"),
        ("Correct format", "format_ok", "prompts"),
        ("Correct in both orders", "both_content", "questions"),
        ("Correct change at fixed order", "switched_content", "pair_orders"),
        ("Both conditions in both orders", "joint_content", "pairs"),
    ]:
        cells = [f"{sum(r['cognition'][key] for r in a):,} / {sum(r['cognition'][total] for r in a):,}"
                 for a in arms]
        yield f"| {label} | {cells[0]} | {cells[1]} |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    saved = json.loads(RESULTS.read_text(encoding="utf-8"))
    if args.runs and saved != collect(args.runs):
        raise SystemExit("Results differ from the run folders")
    report = "\n".join(tables(saved))
    if args.check and report not in (HERE / "README.md").read_text(encoding="utf-8"):
        raise SystemExit("Update the tables in README.md")
    print(report)


if __name__ == "__main__":
    main()
