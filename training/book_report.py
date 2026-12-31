"""Compare final checkpoints with the corresponding NSM-only run, using paired seeds.

    python -m training.book_report s-books --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import math
import statistics

from training import common


def arm(run: dict) -> str:
    mode = run["dataset"]["books"]["schedule"]
    minimum = common.book_min_passes(run["config"]["books"])
    return f"{mode}-full{minimum}" if minimum else mode


def comparison(runs: list[dict]) -> str:
    """Refuse comparisons across corpora, settings or questions."""
    base = runs[0]

    def settings(run):
        cfg, dataset = run["config"], run["dataset"]
        books = dataset["books"]
        return (run["seed"], run["smoke"], run["tokenizer"]["tokenizer_sha256"],
                {k: v for k, v in cfg.items() if k not in ("name", "books")},
                {k: v for k, v in cfg["books"].items() if k not in ("schedule", "min_passes")},
                {k: v for k, v in dataset.items() if k != "books"},
                books["manifest_sha256"], books.get("held_manifest_sha256"), books["held_sha256"], books.get("questions_sha256"))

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
        minimum = common.book_min_passes(run["config"]["books"])
        fixed = base["config"]["books"].get("fixed_rows") and not minimum
        if fixed and any(run[k] != base[k] for k in ("steps", "chat_steps")):
            raise ValueError("fixed-row comparisons require matching main and chat steps")
        result = run["result"]
        mode = arm(run)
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


def retention(deltas: list[float], margin: float) -> tuple[str, float, float]:
    """Two-sided 95% paired t interval in percentage points, fixed three-seed protocol."""
    mean = statistics.mean(deltas)
    if len(deltas) != 3:
        return "screen only", mean, math.inf
    radius = 4.30265273 * statistics.stdev(deltas) / math.sqrt(3)
    if mean + radius < -margin:
        state = "loss"
    elif mean - radius >= -margin:
        state = "within margin"
    else:
        state = "inconclusive"
    return state, mean, radius


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="config name without the schedule suffix")
    parser.add_argument("--seeds", "--seed", type=int, nargs="+", default=[0])
    parser.add_argument("--margin-pp", type=float, default=1.0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if len(args.seeds) not in (1, 3) or len(set(args.seeds)) != len(args.seeds):
        parser.error("provide one pilot seed or three distinct paired seeds")
    if not math.isfinite(args.margin_pp) or args.margin_pp < 0:
        parser.error("margin must be finite and nonnegative")
    root = common.SMOKE if args.smoke else common.RUNS
    version = common.stats()["version"]
    paired = {}
    expected = None
    for seed in args.seeds:
        runs = {}
        # the config's runs under its present name and under its old one (renamed.tsv)
        for path in sorted(p for name in common.config_names(args.name)
                           for p in root.glob(f"*_{name}-*_d{version}_s{seed}/run.json")):
            run = common.read_json(path)
            runs[arm(run)] = run
        if "none" not in runs or len(runs) < 2:
            parser.error(f"need a none control and a book schedule for seed {seed}")
        base = runs.pop("none")
        print(comparison([base, *runs.values()]))
        if args.smoke:
            continue

        def scores(run):
            path = root / run["id"] / "eval" / f"d{version}" / "summary.json"
            results = common.read_json(path)["results"]
            return {k: v["accuracy"] for k, v in results.items() if k.startswith(("valid/", "probe/"))}

        reference = scores(base)
        cfg = base["config"]
        keys = {f"{split}/{lang}" for lang in cfg["data"]["languages"] for split in ("valid", "probe")}
        if not keys.issubset(reference):
            parser.error("incomplete per-language valid/probe metrics")
        identity = (set(runs), set(reference), cfg, base["tokenizer"]["tokenizer_sha256"],
                    {k: v for k, v in base["dataset"]["books"].items() if k.endswith("_sha256")})
        if expected is not None and expected != identity:
            parser.error("paired seeds require identical settings, inputs, arms and metrics")
        expected = identity
        for mode, run in runs.items():
            current = scores(run)
            if set(current) != set(reference):
                parser.error(f"{mode} has different metrics from the control")
            for key, value in reference.items():
                paired.setdefault((mode, key), []).append(100 * (current[key] - value))

    if args.smoke:
        return
    print(f"Paired retention, margin {args.margin_pp:g} pp")
    states = []
    for (mode, key), deltas in sorted(paired.items()):
        state, mean, radius = retention(deltas, args.margin_pp)
        interval = f" ± {radius:.3f}" if math.isfinite(radius) else ""
        print(f"{mode} {key} {mean:+.3f}{interval} pp ({state})")
        states.append(state)
    if "loss" in states:
        raise SystemExit("Evidence of loss beyond the margin")
    if "inconclusive" in states:
        raise SystemExit("Inconclusive retention. Keep the control.")


if __name__ == "__main__":
    main()
