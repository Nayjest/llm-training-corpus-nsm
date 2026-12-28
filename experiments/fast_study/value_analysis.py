"""Audit the Value follow-up against all matched release controls, then regenerate its tables."""

import argparse
import math
from collections import Counter
from statistics import mean

from experiments.fast_study.analyze import (
    LARGE, PARAMETERS, RESULTS, audit, calibration, cases, require, score, transitions,
)
from experiments.fast_study.report import METRICS, table
from experiments.fast_study.run import BPE, CONTROLS, ROOT, VALUE_TRIALS, decay_scale
from training import common

LABELS = {"q": "Qwen3", "packed": "Packed", "value1": "Value",
          "value_decay": "Decay", "value_gated": "Gated", "value_depth": "Depth"}


def expected_parameters(model, arm, budget):
    width, layers = model["hidden_size"], model["layers"]
    extra = layers - 1
    if arm == "value_depth":
        extra += ((layers + 1) // 2) * width
    if arm == "value_gated":
        extra += model["heads"] * width * layers
    tile = 8 if arm == "value_gated" else 1
    channel = 3 * width * tile
    return budget + extra - channel * math.ceil(extra / channel)


def check_trial(d, key, replay):
    row = d["models"][key]
    model = d["cfg"]["model"]
    part = replay["seeds"][str(d["seed"])]
    require(d["tokenizer"] == replay["tokenizer"] == BPE and d["train_records"] == replay["records"], key)
    require([e["sha256"] for e in d["packed"]] == part["text_sha256"], key)
    require(row["chat_hashes"] == {k: part["chat"][k] for k in ("ids_sha256", "mask_sha256")}, key)
    require(row["chat_steps"] == part["chat"]["steps"] and row["chat_targets"] == part["chat"]["targets"], key)
    require(row["parameters"] == expected_parameters(model, key, PARAMETERS[d["size"]]), key)
    require(len(row["scores"]) == 10, key)
    weights = []
    step = 0
    for epoch, checkpoint in zip(d["packed"], row["scores"], strict=True):
        gains = checkpoint["mix"]
        require(len(gains) == model["layers"] - 1 and all(map(math.isfinite, gains)), key)
        scale = 1.
        if key == "value_decay":
            start = step + 20 * ((epoch["steps"] - 1) // 20)
            scale = decay_scale(start / d["steps"])
            require(math.isclose(checkpoint["mix_scale"], scale), key)
        weights.append(scale * mean(gains))
        step += epoch["steps"]
    before = 100 * row["before_chat"]["probe/mean"]["accuracy"]
    require(0 <= before <= 100, key)
    return dict(mix=weights, before_chat=before)


def negatives(answers, passes):
    """Count affirmative errors on checks with one accepted negative word."""
    labels = {"en": ("no", "yes"), "es": ("no", "sí"), "pl": ("nie", "tak"), "uk": ("ні", "так")}
    counts = Counter()
    for q, reply, passed in zip(cases(), answers, passes, strict=True):
        no, yes = labels[q["lang"]]
        if [x.strip().casefold() for x in q["expect"]] != [no]:
            continue
        group = "logic" if q["skill"] == "logic" else "other"
        counts[group] += 1
        counts[group + "_pass"] += passed
        counts[group + "_yes"] += not passed and reply.strip().rstrip(".").casefold() == yes
    require(counts["logic"] == 4 and counts["other"] == 41, "negative questions")
    return dict(counts)


def trial(root, key, size, seed, control, flags, replay, streams):
    folder = root / f"{key}-{size}{seed}"
    run = audit(folder, size, seed, "full", (key,), streams)
    require(run["targets"] == control["targets"], folder)
    d = common.read_json(folder / "metrics.json")
    detail = check_trial(d, key, replay)
    values = run["values"][key]
    if key == "value_decay":
        detail["base_mix"] = control["mix"]
        detail["raw_mix"] = [mean(e["mix"]) for e in d["models"][key]["scores"]]
        detail["scale"] = [e["mix_scale"] for e in d["models"][key]["scores"]]
    raw = common.read_json(folder / f"{key}.json")
    answers = score(raw)[1]
    detail["negative"] = {key: negatives(raw["answers"], answers)}
    for arm in CONTROLS:
        saved = common.read_json(root / control["job"] / f"{arm}.json")
        detail["negative"][arm] = negatives(saved["answers"], flags[arm])
    delta = {}
    detail["controls"] = {}
    for arm in CONTROLS:
        base = control["values"][arm]
        detail["controls"][arm] = {m: base[m] for m in ("probe", "bench", "all")}
        change = {k: values[k] - base[k] for k in ("probe", "all", "bench", "uk", *METRICS)}
        change.update(transitions(answers, flags[arm]))
        require(change["gained"] - change["lost"] == change["all"], key)
        require(change["core_gained"] - change["core_lost"] == change["bench"], key)
        delta[arm] = change
    skills = sorted({q["skill"] for q in cases()})
    detail["by_skill"] = {k: values[k] - control["values"]["packed"][k] for k in skills}
    require(sum(detail["by_skill"].values()) == delta["packed"]["all"], key)
    detail["chat_change"] = [a["probe"] - b["probe"] for a, b in zip(
        run["curves"][key], control["curves"]["packed"], strict=True)]
    prefix = {a: calibration(d, key, field) for a, field in (("q", "calibration"), ("packed", "packed_calibration"))}
    return dict(source=d["source"], seed=seed, size=size, arm=key, values=values, changes=delta, prefix=prefix,
                probe=[x["probe"] for x in run["curves"][key]], **detail)


def collect(root=RESULTS, partial=False):
    streams, runs = {}, []
    replay = common.read_json(root / "replay.json")
    for size in LARGE:
        for seed in range(3):
            folder = root / f"{size}{seed}"
            ctrl = audit(folder, size, seed, "full", CONTROLS, streams)
            flags = {a: score(common.read_json(folder / f"{a}.json"))[1] for a in CONTROLS}
            for key in VALUE_TRIALS:
                path = root / f"{key}-{size}{seed}" / "metrics.json"
                if partial and (not path.exists() or not common.read_json(path)["complete"]):
                    continue
                runs.append(trial(root, key, size, seed, ctrl, flags, replay, streams))
    require(len({r["source"] for r in runs}) <= 1, "training source")
    return runs


def eligible(group):
    """Apply the same joint decision at every size. Missing runs cannot pass."""
    if sorted((r["size"], r["seed"]) for r in group) != sorted((s, i) for s in LARGE for i in range(3)):
        return False
    if len({r["arm"] for r in group}) != 1:
        return False
    for size in LARGE:
        rows = [r for r in group if r["size"] == size]
        if any(mean(r["changes"]["packed"][k] for r in rows) <= 0 for k in ("all", "probe")):
            return False
        if mean(r["prefix"]["q"]["speed"] for r in rows) <= 0:
            return False
    return True


def coefficients(runs):
    rows = []
    for size in LARGE:
        selected = [r for r in runs if r["arm"] == "value_decay" and r["size"] == size]
        if selected:
            for epoch in (5, 7, 9, 10):
                values = [mean(r[k][epoch - 1] for r in selected) for k in ("base_mix", "raw_mix", "scale", "mix")]
                rows.append([size.upper(), epoch, *[f"{v:.3f}" for v in values],
                             f"{100 * (values[3] / values[0] - 1):+.1f}%"])
    return table(["Size", "Epoch", "Original Value", "Learned in Decay", "Multiplier", "Effective mix",
                  "Change vs Value"], rows)


def breakdown(runs):
    counts = Counter(q["skill"] for q in cases())
    columns = [(s, k) for s in LARGE for k in VALUE_TRIALS]
    headings = [f"{s.upper()} {LABELS[k]}" for s, k in columns]
    rows = []
    for skill, n in counts.most_common():
        row = [f"{skill} /{n}"]
        for size, key in columns:
            changes = [r["by_skill"][skill] for r in runs if r["size"] == size and r["arm"] == key]
            row.append(f"{mean(changes):+.1f}" if changes else "–")
        rows.append(row)
    return table(["Check family", *headings], rows)


def negative_table(runs):
    rows = []
    for arm, label in LABELS.items():
        # A given baseline was shared by all three candidates.
        pairs = {(r["size"], r["seed"]): r["negative"][arm] for r in runs if arm in r["negative"]}
        if not pairs:
            continue
        counts = sum((Counter(item) for item in pairs.values()), Counter())
        rows.append([label, len(pairs), *[f"{counts[group + suffix]} / {counts[group]}"
                                         for group in ("logic", "other") for suffix in ("_pass", "_yes")]])
    return table(["Decoder", "Runs", "Logic passed", "Logic answered yes", "Other passed", "Other answered yes"], rows)


def overview(runs):
    # Reuse each control once per size and seed, even when it has three challengers.
    metrics = ("probe", "bench", "all")
    scores = {arm: {} for arm in LABELS}
    for r in runs:
        pair = r["size"], r["seed"]
        scores[r["arm"]][pair] = tuple(r["values"][m] for m in metrics)
        for arm in CONTROLS:
            scores[arm][pair] = tuple(r["controls"][arm][m] for m in metrics)
    rows = []
    for arm, pairs in scores.items():
        if not pairs:
            continue
        chat, core, total = map(mean, zip(*pairs.values(), strict=True))
        wins = sum(v[0] > scores["packed"][k][0] and v[2] > scores["packed"][k][2]
                   for k, v in pairs.items())
        rows.append([LABELS[arm], len(pairs), f"{chat:.2f}%", f"{core:.1f}", f"{total:.1f}",
                     wins if arm != "packed" else "–"])
    return table(["Decoder", "Runs", "Exact chat", "Core /495", "All /881", "Wins on both vs Packed"], rows)


def report(runs):
    quality, paired, phases, skills, seeds = [], [], [], [], []
    progress = []
    for key in VALUE_TRIALS:
        group = [r for r in runs if r["arm"] == key]
        for size in (*LARGE, "all"):
            rows = [r for r in group if size == "all" or r["size"] == size]
            if not rows:
                continue
            label = f"{size.upper()} · {LABELS[key]}"
            quality.append([label, len(rows), f"{mean(r['values']['probe'] for r in rows):.2f}%",
                            f"{mean(r['values']['bench'] for r in rows):.1f}",
                            f"{mean(r['values']['all'] for r in rows):.1f}",
                            *[f"{mean(r['prefix'][a]['speed'] for r in rows):+.1f}%" for a in ("q", "packed")]])
            paired.append([label, *[f"{mean(r['changes'][a][m] for r in rows):+.2f}"
                                    for a in ("packed", "value1") for m in ("probe", "bench", "all")],
                           *[sum(r["changes"]["packed"][m] > 0 for r in rows) for m in ("probe", "all")]])
            if size == "all":
                continue
            progress.append([label, *[f"{mean(r['chat_change'][i] for r in rows):+.2f}" for i in range(10)]])
            phases.append([label, *[f"{mean(r['probe'][i] for r in rows):.2f}%" for i in (0, 4, 8)],
                           f"{mean(r['before_chat'] for r in rows):.2f}%",
                           f"{mean(r['probe'][-1] for r in rows):.2f}%",
                           f"{mean(r['probe'][-1]-r['before_chat'] for r in rows):+.2f}",
                           f"{mean(r['mix'][-1] for r in rows):.3f}"])
            skills.append([label, *[f"{mean(r['changes']['packed'][m] for r in rows):+.1f}" for m in METRICS]])
            for r in rows:
                v, p = r["values"], r["changes"]["packed"]
                seeds.append([label, r["seed"], f"{v['parameters']:,}", f"{v['probe']:.2f}%", v["bench"], v["all"],
                              f"{p['probe']:+.2f}", f"{p['bench']:+d}", f"{p['all']:+d}",
                              f"{p['gained']} / {p['lost']}"])
    winners = [LABELS[k] for k in VALUE_TRIALS if eligible([r for r in runs if r["arm"] == k])]
    decision = ("Candidates meeting the joint criterion include " + ", ".join(winners) + "."
                if winners else "No candidate met the joint criterion across all sizes.")
    if len(runs) != 27:
        decision = "Partial results. No promotion decision."
    return "\n\n".join([
        "# Value follow-up on 0.23.0",
        f"**{decision}** The [protocol](value_trials.md) defines the variants and decision rule. "
        f"The tables use {len(runs)} completed runs and [matched controls](results.md#final-quality).",
        "## Across S, M and L",
        "Each size and seed pair has equal weight. A joint win means higher exact chat accuracy and more "
        "passes out of 881 than Packed on the same pair. The selection rule uses means at each size.",
        overview(runs),
        "![Paired differences in exact chat accuracy and passed checks](value_changes.png)",
        "## Final quality and paired throughput",
        "Chat is exact held-out accuracy averaged over four languages. Core and All count passed checks. "
        "Rates compare text targets per second within each host over steps 21–100 only. ALL means the "
        "unweighted mean over completed size and seed pairs.",
        table(["Size · variant", "Runs", "Chat", "Core /495", "All /881", "Rate vs Qwen3", "Rate vs Packed"], quality),
        "## Differences from Packed and unmodified Value",
        "Chat changes are in percentage points. Wins count paired runs with a strictly higher score than Packed.",
        table(["Size · variant", "Chat vs Packed", "Core vs Packed", "All vs Packed", "Chat vs Value",
               "Core vs Value", "All vs Value", "Chat wins", "All wins"], paired),
        "## Learning before and after the chat phase",
        "Mean exact chat accuracy. The last column is the mean effective interpolation coefficient in later "
        "layers at the end of training. Chat training and the last text epoch have separate measurements.",
        table(["Size · variant", "Epoch 1", "Epoch 5", "Epoch 9", "Epoch 10 before chat", "After chat",
               "Chat gain, pp", "Mean mix"], phases),
        "### Exact chat differences from Packed by epoch",
        "Entries are percentage points. Epoch 10 includes the chat phase for both models.",
        table(["Size · variant", *range(1, 11)], progress),
        "## Did the multiplier reduce the first-layer contribution?",
        "The effective coefficient multiplies the learned scalar by the scheduled multiplier. "
        "Scalars are unconstrained. Each cell averages over later layers and seeds. "
        "A coefficient describes interpolation between value vectors before attention. "
        "It does not measure the fraction of information coming from a layer.",
        coefficients(runs),
        "## Changes in passed checks from Packed",
        "Each column shows the mean difference on the indicated subset. The subsets overlap.",
        table(["Size · variant", *METRICS.values()], skills),
        "### All check families",
        "Each check belongs to exactly one row. The numbers are mean passes gained or lost relative to "
        "Packed, rounded independently. The chat family here uses first-line checks, while the held-out "
        "chat metric above requires exact whole answers.",
        breakdown(runs),
        "### Answering yes when the reference says no",
        "Exploratory breakdown after seeing the logic results. There are four negative checks on the same "
        "logic story in different languages and another 41 checks where the only accepted answer is the "
        "negative word in the question language. Passed uses the regular grader. Answered yes counts failed "
        "replies equal to the corresponding affirmative word after ignoring case, spaces around the reply "
        "and trailing periods. Counts pool repeated questions across runs. They are descriptive and cannot "
        "establish a general reasoning deficit.",
        negative_table(runs),
        "## Per-seed scores",
        "Differences compare against Packed on the same size and seed. Gained and lost count individual "
        "checks that changed outcome out of 881.",
        table(["Size · variant", "Seed", "Parameters", "Chat", "Core /495", "All /881", "Δ chat, pp",
               "Δ core", "Δ all", "Gained / lost"], seeds),
    ]) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="print completed pairs without updating the report")
    args = parser.parse_args()
    rows = collect(partial=args.partial)
    md = report(rows)
    if not args.partial:
        common.write_json(RESULTS / "value_summary.json", rows)
        (ROOT / "value_results.md").write_text(md, encoding="utf-8", newline="\n")
    print(md)
