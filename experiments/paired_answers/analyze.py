"""Rebuild the measured tables from the committed seed files."""
import argparse
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent
SEEDS = range(3)
ARMS = ("base", "rank", "stable", "weighted", "joint", "shuffled")
DIAGNOSTICS = ("question", "state", "control", "predict", "unrelated")


def read(name, seed):
    return json.loads((HERE / f"{name}{seed}.json").read_bytes())


def steps(rows):
    return next((str(r["step"]) for r in rows if r["both"] >= 0.9 * r["groups"]), "–")


def followups():
    """Summarize the two independent screens on their own held groups."""
    lines = ["", "## State after each narrated step", "",
             "GPU runs. Each seed uses the original 512 probe groups. Steps to 90% use",
             "all four correct answers on validation. A dash means the target was missed.", "",
             "| Arm | Exact /2048 | Changed /512 | Stable /512 | All four /512 | Best valid /512 | Steps to 90% |",
             "|---|---|---|---|---|---|---|"]

    def show(items):
        return ", ".join(map(str, items))

    for arm in ("base", "ledger", "shuffled"):
        trials = [read("ledger", i)[arm] for i in SEEDS]
        columns = [show(t["probe"][m] for t in trials) for m in ("exact", "changed", "stable", "both")]
        columns.append(show(max(v["both"] for v in t["valid"]) for t in trials))
        columns.append(show(next((v["step"] for v in t["valid"] if v["both"] >= 0.9*512), "–")
                            for t in trials))
        lines.append("| " + " | ".join([arm, *columns]) + " |")

    runs = [read("counts", i) for i in SEEDS]
    assert len({r["inputs"]["train"] for r in runs}) == len(runs)
    for s in ("valid", "probe"):
        assert len({r["inputs"][s] for r in runs}) == 1
    for run in runs:
        assert len({t["train_rows"] for t in run["results"].values()}) == 1
        assert run["results"]["added"]["targets"] == run["results"]["shuffled"]["targets"]
    first = runs[0]["results"]["added"]
    n, stable = [first["probe"][part]["n"] for part in ("changed", "stable")]
    valid = first["valid"][0]["changed"]["n"]
    zero = runs[0]["zero"]
    assert all(r["zero"] == zero and r["zero"]["n"] == n for r in runs)
    lines += ["", "## Free places after an edit", "",
              "Each seed has the same probe pairs. The first three scores use the pairs",
              "with a different final count. The fourth uses the old unchanged count controls.",
              "The validation threshold is 90% of the changing count pairs correct on both sides.", "",
              f"Always answering zero scores {zero['count']}/{2*n} individual answers and "
              f"{zero['pair']}/{n} complete changing pairs on the probe.", "",
              f"| Arm | Each count /{2*n} | Both /{n} | Original four /{n} | Stable pairs /{stable} | "
              f"Best valid /{valid} | Steps to 90% | Records | Targets |",
              "|---|---|---|---|---|---|---|---|---|"]
    for arm in ("repeat", "added", "shuffled"):
        trials = [run["results"][arm] for run in runs]
        for t in trials:
            assert [v["step"] for v in t["valid"]] == [192, 384, 576, 768]
            assert t["probe"]["changed"]["n"] == n and t["probe"]["stable"]["n"] == stable
            assert all(v["changed"]["n"] == valid for v in t["valid"])
        columns = [show(t["probe"]["changed"][k] for t in trials) for k in ("count", "pair", "four")]
        columns.append(show(t["probe"]["stable"]["pair"] for t in trials))
        columns.append(show(max(v["changed"]["pair"] for v in t["valid"]) for t in trials))
        columns.append(show(next((v["step"] for v in t["valid"] if v["changed"]["pair"] >= 0.9*valid), "–")
                            for t in trials))
        columns += [show(t[k] for t in trials) for k in ("train_rows", "targets")]
        lines.append("| " + " | ".join([arm, *columns]) + " |")
    return lines


def cancellations():
    """Report each of the three tasks separately, with the same held inputs across seeds."""
    lines = ["", "## Cancellations", "",
             "Exact includes the answer token and EOS. Whole requires every answer",
             "in the pair or quartet. Steps to 90% use whole validation groups.",
             "A dash means no checkpoint reached the target. Each column lists seeds 0, 1, 2.", "",
             "| Screen | Arm | Task | Exact | Whole | Best valid (whole) | Steps to 90% |",
             "|---|---|---|---|---|---|---|"]

    def show(items):
        return ", ".join(map(str, items))

    for name, arms, tasks in [
        ("change", ("old", "new", "shuffled"), (("one", 2), ("two", 4), ("long", 2), ("original", 4))),
        ("bind", ("plain", "split", "random", "local", "local_random",
                  "same_vocab", "same_vocab_random"), (("roles", 4),)),
        ("release", ("direct", "shuffled"), (("one", 2),)),
    ]:
        runs = [read(name, seed) for seed in SEEDS]
        assert [r["seed"] for r in runs] == list(SEEDS)
        assert len({r["inputs"]["train"] for r in runs}) == len(runs)
        for split in ("valid", "probe"):
            assert len({r["inputs"][split] for r in runs}) == 1
        for arm in arms:
            trials = [r["results"][arm] for r in runs]
            for task, width in tasks:
                def score(row):
                    return row if task == "roles" else row[task]

                results = [score(t["probe"]) for t in trials]
                n, = {r.get("groups", 512) for r in results}
                best = [max(score(v)["whole"] for v in t["valid"]) for t in trials]
                at = [next((v["step"] for v in t["valid"]
                            if score(v)["whole"] >= 0.9 * score(v).get("groups", 512)), "–")
                      for t in trials]
                exact = show(r["exact"] for r in results)
                whole = show(r["whole"] for r in results)
                lines.append(f"| {name} | {arm} | {task} | {exact} / {n * width} | {whole} / {n} | "
                             f"{show(best)} | {show(at)} |")
    return lines


def adaptation():
    runs = [read("adapt", seed) for seed in SEEDS]
    assert all(r["seed"] == i and r["inputs"] == runs[0]["inputs"]
               and r["checkpoint"] == runs[0]["checkpoint"] for i, r in enumerate(runs))
    lines = ["", "## One chat pass on S", "",
             "All runs start from the same S checkpoint trained on 0.38.0. The release probe is",
             "a subset of the short probe. Exact includes the digit, period and turn terminator.",
             "Steps to 90% use both answers correct on the short validation pairs.", "",
             "| Seed | Arm | Steps | Best valid /576 | Steps to 90% | Short exact /1152 | Short pairs /576 "
             "| Release pairs /102 | Long exact /1152 | Long pairs /576 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for run in runs:
        for name in ("base", "direct", "shuffled"):
            trial = run[name]
            valid = trial.get("valid", [])
            elapsed = valid[-1]["step"] if valid else 0
            if valid:
                assert elapsed == (run["rows"] + 3) // 4
            best = max((v["whole"] for v in valid), default="–")
            at = next((v["step"] for v in valid if v["whole"] >= 0.9 * v["n"]), "–")
            short, subset, long = [trial[task] for task in ("probe", "release", "long")]
            assert (short["n"], subset["n"], long["n"]) == (576, 102, 576)
            for task in (short, subset, long, *valid):
                assert sum(task["by_language"].values()) == task["whole"]
                assert task["whole"] * 2 <= task["exact"] <= task["digit"] <= task["n"] * 2
            lines.append(f"| {run['seed']} | {name} | {elapsed} | {best} | {at} | "
                         f"{short['exact']} | {short['whole']} | {subset['whole']} | "
                         f"{long['exact']} | {long['whole']} |")
    return lines


def report():
    runs = [read("seed", seed) for seed in SEEDS]
    assert len({r["inputs"]["train"] for r in runs}) == len(runs)
    for split in ("valid", "probe"):
        assert len({r["inputs"][split] for r in runs}) == 1
    for i, run in enumerate(runs):
        assert (run["seed"], run["steps"], run["batch"]) == (i, 384, 4)
        assert tuple(run["results"]) == ARMS
    lines = ["# Paired answer results", "",
             "Held-out probe at the last update, in seed order 0, 1, 2. Each seed has 512 groups.",
             "Exact counts individual replies including EOS. Changed and stable require both sides.",
             "All four requires both sides of both questions. Ranked compares Yes and No on the",
             "changed question and requires both choices correct. All but ranked require EOS.",
             "Each percentage is the mean across seeds.", "",
             "| Arm | Exact /2048 | Exact % | Changed /512 | Stable /512 | All four /512 | Ranked /512 |",
             "|---|---|---:|---|---|---|---|"]
    valid = ["", "## Validation during training", "",
             "Best all-four count on the 512 validation groups and the first measured step",
             "at or above 90%. A dash means the arm never reached that level at a checkpoint.",
             "Scores were logged every 96 steps. Checkpoints were not selected on probe.", "",
             "| Arm | Best /512 | Steps to 90% | Seeds reaching 90% |", "|---|---|---|---:|"]
    for arm in (*ARMS, *DIAGNOSTICS):
        records = [r["results"][arm] for r in runs] if arm in ARMS else [read(arm, s) for s in SEEDS]
        for r in records:
            assert [v["step"] for v in r["valid"]] == [96, 192, 288, 384]
            for sample in [r["probe"], *r["valid"]]:
                assert sample["groups"] == 512
                assert 0 <= sample["both"] <= min(sample["changed"], sample["stable"])
                assert sample["exact"] <= 2048

        def column(metric):
            return ", ".join(str(r["probe"][metric]) for r in records)

        pct = 100 * mean(r["probe"]["exact"] for r in records) / 2048
        lines.append(f"| {arm} | {column('exact')} | {pct:.2f} | {column('changed')} | "
                     f"{column('stable')} | {column('both')} | {column('ranked')} |")
        best = [str(max(v["both"] for v in r["valid"])) for r in records]
        reached = [steps(r["valid"]) for r in records]
        valid.append(f"| {arm} | {', '.join(best)} | {', '.join(reached)} | {3 - reached.count('–')} |")
    lines += ["", "Correct intermediate status out of 2,048 prompts per seed", "",
              "| Target | 0 | 1 | 2 |", "|---|---:|---:|---:|"]
    for arm in ("predict", "unrelated"):
        statuses = " | ".join(str(read(arm, s)["probe"]["status_right"]) for s in SEEDS)
        lines.append(f"| {arm} | {statuses} |")
    return "\n".join(lines + valid + followups() + cancellations() + adaptation()) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE / "RESULTS.md"
    if args.check:
        if path.read_text(encoding="utf-8") != report():
            raise SystemExit("stale results")
    else:
        path.write_text(report(), encoding="utf-8", newline="\n")
