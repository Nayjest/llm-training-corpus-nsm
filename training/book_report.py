"""Compare final checkpoints with the corresponding NSM-only run, one seed and size at a time.

    python -m training.book_report qwen3-s-books --seed 0
"""

from __future__ import annotations

import argparse

from training import common


def comparison(runs: list[dict]) -> str:
    """Refuse comparisons across corpora, settings or questions."""
    base = runs[0]

    def settings(run):
        cfg, dataset = run["config"], run["dataset"]
        books = dataset["books"]
        return (run["seed"], run["smoke"], run["tokenizer"]["tokenizer_sha256"],
                {k: v for k, v in cfg.items() if k not in ("name", "books")},
                {k: v for k, v in cfg["books"].items() if k != "schedule"},
                {k: v for k, v in dataset.items() if k != "books"},
                books["manifest_sha256"], books["held_sha256"], books.get("questions_sha256"))

    if base["dataset"]["books"]["schedule"] != "none":
        raise ValueError("the first run must be the none control")
    header = f"Datasets {base['dataset']['version']}, seed {base['seed']}, final weights."
    if base["smoke"]:
        header += " Smoke runs only. Retention and transfer are untested."
    lines = [header, "", "| order | steps incl. chat | valid | change (pp) | probe | change (pp) | reading | held PPL |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for run in runs:
        if run["status"] != "done" or settings(run) != settings(base):
            raise ValueError(f"{run['id']} is unfinished or differs from the control")
        result = run["result"]
        mode = run["dataset"]["books"]["schedule"]
        reading = result["books"]["reading"]
        qa = f"{reading['all']['right']}/{reading['all']['questions']}" if reading else "n/a"
        cells = [mode, f"{run['steps'] + run['chat_steps']:,}"]
        for split in ("valid", "probe"):
            accuracy = result[split]["accuracy"]
            delta = accuracy - base["result"][split]["accuracy"]
            cells.extend([f"{accuracy:.2%}", f"{100 * delta:+.2f}"])
        cells.extend([qa, f"{result['books']['held']['all']['perplexity']:.2f}"])
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="config name without the schedule suffix")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = common.SMOKE if args.smoke else common.RUNS
    version = common.stats()["version"]
    runs = {}
    for path in sorted(root.glob(f"*_{args.name}-*_d{version}_s{args.seed}/run.json")):
        run = common.read_json(path)
        runs[run["dataset"]["books"]["schedule"]] = run
    if "none" not in runs:
        parser.error("run --book-schedule none for the same config and seed first")
    base = runs.pop("none")
    print(comparison([base, *runs.values()]))
    if args.smoke:
        return
    # Compare unrounded scores. A mean gain must not hide a loss in one language.
    def scores(run):
        path = root / run["id"] / "eval" / f"d{version}" / "summary.json"
        return {key: v["accuracy"] for key, v in common.read_json(path)["results"].items()
                if key.startswith(("valid/", "probe/"))}
    reference = scores(base)
    losses = []
    for mode, run in runs.items():
        current = scores(run)
        for key, score in reference.items():
            if current[key] < score:
                losses.append(f"{mode} {key} {100 * (current[key] - score):+.3f} pp")
    if losses:
        raise SystemExit("Below the NSM control\n" + "\n".join(losses))


if __name__ == "__main__":
    main()
