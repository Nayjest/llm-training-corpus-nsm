"""Tabulate the checked six-language audit and individual pilot runs."""

import argparse
from collections import Counter
import json
from pathlib import Path


def summarize(folder):
    study = json.loads((folder / "mix.json").read_text(encoding="utf-8"))
    if set(study) != {"de", "en", "es", "fr", "pl", "uk"}:
        raise ValueError("the coverage pass did not finish")
    print("Exposure across six languages")
    print("| Schedule | Draws | Unique texts | Token slots | Geography | Pairs | Rare both | Held prompts |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name in ("fixed", "full", "balanced", "guarded"):
        totals = Counter()
        for row in study.values():
            totals.update({k: v for k, v in row[name].items() if isinstance(v, int)})
        print(
            f"| {name} | {totals['rows']:,} | {totals['unique']:,} | {totals['chat_tokens']:,} | "
            f"{totals['geography']/totals['rows']:.1%} | {totals['pairs']:,} | "
            f"{totals['rare_both']:,} | {totals['held_prompts']} |"
        )
    print()
    base = None
    results = {}
    for path in sorted(folder.glob("pilot-*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if base is None:
            base = run["base"]
        if base != run["base"]:
            raise ValueError("baseline changed")
        for arm, trial in run.items():
            if not isinstance(trial, dict) or arm == "base":
                continue
            key = (run["seed"], arm)
            if key in results:
                raise ValueError(f"duplicate pilot {key}")
            if trial["steps"] != 55 * run.get("until", 10):
                raise ValueError(f"unexpected budget {key}")
            results[key] = trial

    if not results:
        return
    print("Number of exact answers, including the end of turn")
    cols = list(base)
    print("| Run | Valid | " + " | ".join(cols) + " |")
    print("|---|" + "---:|" * (len(cols) + 1))
    n = sum(v[1] for k, v in base.items() if k.startswith("valid_"))
    print(f"| Total | {n} | " + " | ".join(str(base[k][1]) for k in cols) + " |")
    rows = [("base", base)] + [
        (f"{arm} seed {seed} step {step}", r["scores"][str(step // 55)])
        for step in (275, 550)
        for (seed, arm), r in sorted(results.items())
        if r["steps"] >= step
    ]
    for label, scores in rows:
        if {k: v[1] for k, v in scores.items()} != {k: v[1] for k, v in base.items()}:
            raise ValueError("test denominators changed")
        exact = sum(v[0] for k, v in scores.items() if k.startswith("valid_"))
        print(f"| {label} | {exact} | " + " | ".join(str(scores[k][0]) for k in cols) + " |")
    print()
    print("| Run | Steps | Inputs | Answer targets |")
    print("|---|---:|---:|---:|")
    for (seed, arm), r in sorted(results.items()):
        print(f"| {arm} {seed} | {r['steps']} | {r['tokens']:,} | {r['answer_tokens']:,} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path(__file__).with_name("results"))
    summarize(parser.parse_args().folder)
