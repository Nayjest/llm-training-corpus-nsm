"""Check the pairing, then regenerate the refinement tables from the saved counts."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
from statistics import mean

from training import bench, bench_v1, common

ROOT = Path(__file__).parent
ARMS = ("base", "replay", "fresh")
CHECKS = ("named_word", "named_letter", "fact_word", "fact_letter", "bare_named_word", "bare_fact_word")
PROBES = {"para_new", "para_seen", "grounding", "thread"}


def require(ok, label):
    if not ok:
        raise ValueError(f"Unmatched or incomplete result at {label}")


def original_items():
    """The four question files used for this study, before #487 added cases."""
    import yaml

    runner = bench.runner()
    cases = []
    for code in ("en", "es", "pl", "uk"):
        path = f"3c51513e9b5d7aecb9b8b552d1aa3505aca7af81:bench/cases/{code}.yaml"
        text = subprocess.check_output(["git", "show", path], cwd=common.REPO).decode("utf-8")
        cases.extend(dict(case, lang=code) for case in yaml.safe_load(text))
    items = [{"id": runner.name(c), "skill": c["skill"], "lang": c["lang"], "question": q,
              "text": c["text"].strip(), "prompt": prompt, "expect": expect, "reject": reject}
             for c in cases for q, prompt, expect, reject in runner.checks(c)]
    require(hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest() ==
            common.read_json(ROOT / "results.json")["bench_sha256"], "benchmark revision")
    return items


def collect(directory):
    items = original_items()
    runs = {}
    for path in sorted(directory.glob("*.json")):
        result = common.read_json(path)
        key, arm = result["source"], result["arm"]
        rows = common.read_jsonl(path.with_suffix(".jsonl"))
        require(len(rows) == len(items) == 925, path)
        rescored = bench_v1.score(items, [r["answer"] for r in rows], [r["ended"] for r in rows])
        require(rescored == rows and bench.totals(rows) == result["bench"], path)
        run = runs.setdefault(key, dict(weights=result["weights"], arms={}))
        require(run["weights"] == result["weights"] and arm not in run["arms"], path)
        require(key.endswith(f"_s{result['seed']}"), path)
        stats = result["stats"]
        record = {"ended": sum(r["ended"] for r in rows), "passed": sum(r["passed"] for r in rows)}
        if arm != "base":
            record.update(steps=stats["steps"], lr=stats["lr"], rate=stats["rate"],
                          supervised=stats["supervised"], inserted=stats.get("answer_tokens", 0),
                          instructions=stats.get("records", 0))
        record["languages"] = {k: v["passed"] for k, v in result["bench"]["by_lang"].items()}
        record["skills"] = {k: v["passed"] for k, v in result["bench"]["by_skill"].items()}
        record["checks"] = result["checks"]
        run["arms"][arm] = record
    fingerprint = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    return dict(bench_sha256=fingerprint, runs=runs)


def groups(results):
    grouped = defaultdict(list)
    for name, run in results["runs"].items():
        size, version, seed = re.fullmatch(r"\d{4}-\d\d-\d\d_qwen3-(.)-c-e10_d([0-9.]+)_s(\d)", name).groups()
        require(len(run["weights"]) == 64, name)
        arms = run["arms"]
        require(set(arms) == set(ARMS) | ({"low", "lowreplay"} if seed == "0" else set()), name)
        for arm, row in arms.items():
            require(sum(row["languages"].values()) == sum(row["skills"].values()) == row["passed"], name)
            for key in CHECKS:
                check = row["checks"][key]
                n = 2 if key.startswith("bare_") else 4
                require(check["total"] == 96 * n and check["scenes"] == 96, name)
                require(0 <= check["complete"] * n <= check["passed"] <= check["total"], name)
            if arm == "base":
                continue
            fresh = arm in ("fresh", "low")
            require(row["steps"] == 96 and row["lr"] == (1.5e-5 if arm.startswith("low") else 6e-5), name)
            require(row["rate"] == (0.5 if fresh else 0), name)
            require(row["instructions"] == (384 if fresh else 0), name)
            require(row["supervised"] - row["inserted"] == arms["replay"]["supervised"], name)
            require(row["inserted"] == (arms["fresh"]["inserted"] if fresh else 0), name)
        grouped[(version, size.upper())].append((int(seed), arms))
    require(set(grouped) == {("0.18.0", "S"), ("0.18.0", "M"),
                             ("0.24.0", "L")}, "missing size or release")
    for group, rows in grouped.items():
        require(sorted(seed for seed, _ in rows) == [0, 1, 2], group)
    return {f"{size} / {v}": [r for seed, r in sorted(grouped[v, size])]
            for v, size in sorted(grouped, key=lambda g: (g[0], "SML".index(g[1])))}


def tables(results):
    sets = groups(results)
    lines = ["# Paired continuation results", "",
             "All numbers are mean counts over three seeds unless the seeds are shown individually.",
             "Each column uses the same initial weights within a seed.", "",
             "## Correct chat replies out of 925", "",
             "| Size / data | Original | Replay | Fresh |",
             "|---|---:|---:|---:|"]
    for group, runs in sets.items():
        entries = [f'{mean(r[a]["passed"] for r in runs):.1f}' for a in ARMS]
        lines.append("| " + " | ".join([group] + entries) + " |")
    lines += ["", "## Differences in correct replies", "",
              "Each cell lists seed 0, 1 and 2. Compare replay with the original to isolate",
              "the extra training phase, then compare fresh with replay to isolate insertion.", "",
              "| Size / data | Replay − original | Fresh − replay | Fresh − original |",
              "|---|---|---|---|"]
    for group, runs in sets.items():
        pairs = (("replay", "base"), ("fresh", "replay"), ("fresh", "base"))
        entries = [", ".join(f'{r[a]["passed"] - r[b]["passed"]:+d}' for r in runs) for a, b in pairs]
        lines.append("| " + " | ".join([group] + entries) + " |")
    lines += ["", "## Where the score changes", "",
              "The 495 core questions exclude wording, grounding and thread probes.",
              "The Ukrainian column spans all skills and overlaps the other columns.", "",
              "| Size / data | Arm | Core / 495 | New wording / 240 | Grounding / 66 | Ukrainian / 228 | Ended / 925 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for group, runs in sets.items():
        for arm in ARMS:
            records = [r[arm] for r in runs]
            cells = [[row["passed"] - sum(row["skills"][s] for s in PROBES),
                      row["skills"]["para_new"], row["skills"]["grounding"],
                      row["languages"]["uk"], row["ended"]] for row in records]
            lines.append("| " + " | ".join([group, arm] + [f"{mean(c):.1f}" for c in zip(*cells)]) + " |")
    lines += ["", "## Instruction checks outside the benchmark", "",
              "The first four scores are out of 384. Given means the target name appears in the",
              "request. Fact asks who performed an action. Both counts the scenes where changing",
              "the question about the same facts produced both correct names without options.", "",
              "| Size / data | Arm | Given name | Given letter | Fact name | Fact letter | Both / 96 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for group, runs in sets.items():
        for arm in ARMS:
            checks = [r[arm]["checks"] for r in runs]
            cells = [f'{mean(c[k]["passed"] for c in checks):.1f}' for k in CHECKS[:4]]
            cells.append(f'{mean(c["bare_fact_word"]["complete"] for c in checks):.1f}')
            lines.append("| " + " | ".join([group, arm] + cells) + " |")
    lines += ["", "## Ability to answer both questions without options", "",
              "Each row pools the three seeds. In each scene the two questions",
              "have different correct answers. Unchanged counts identical normalized responses.",
              "", "| Size / data | Arm | Scenes | Both correct | Unchanged |",
              "|---|---|---:|---:|---:|"]
    for group, runs in sets.items():
        for arm in ARMS:
            checks = [r[arm]["checks"]["bare_fact_word"] for r in runs]
            cells = [str(sum(c[k] for c in checks)) for k in ("scenes", "complete", "unchanged")]
            lines.append("| " + " | ".join([group, arm] + cells) + " |")
    lines += ["", "## Exploratory lower learning rate, seed 0 only", "",
              "| Size / data | Base | Replay | Fresh | Lower replay | Lower fresh |",
              "|---|---:|---:|---:|---:|---:|"]
    for group, runs in sets.items():
        scores = [str(runs[0][arm]["passed"]) for arm in (*ARMS, "lowreplay", "low")]
        lines.append("| " + " | ".join([group] + scores) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, help="directory with the raw run JSON and chat replies")
    args = parser.parse_args()
    saved = ROOT / "results.json"
    result = collect(args.collect) if args.collect else common.read_json(saved)
    report = tables(result)
    if args.collect:
        common.write_json(saved, result)
        (ROOT / "results.md").write_text(report, encoding="utf-8", newline="\n")
    else:
        require(report == (ROOT / "results.md").read_text(encoding="utf-8"), "results.md")
    print(report)
