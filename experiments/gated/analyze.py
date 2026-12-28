"""Validate raw paired results and regenerate the selection tables with the standard library."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).parent
KEYS = [s + str(i) for s in "sml" for i in range(3)]
ARMS = ["gated", "legacy", "sat", "dynamic", "no_value", "muon", "higher_lr"]


FOLLOWUP = ["gated", "legacy", "sat", "dynamic", "higher_lr", "sat_lr"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def table(header, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([line(header), line(["---"] + ["---:"] * (len(header) - 1)), *map(line, rows)])


def read(path):
    return json.loads(path.read_bytes())


def throughput(m, targets):
    windows = m["windows"]
    check([w["step"] for w in windows] == list(range(30, 601, 30)), "missing window")
    check(all(w["seconds"] > 0 and math.isfinite(w["loss"]) for w in windows), "invalid window")
    check(sum(w["tokens"] for w in windows) == targets, "unequal training budget")
    warm = windows[1:]
    rate = sum(w["tokens"] for w in warm) / sum(w["seconds"] for w in warm)
    check(math.isclose(m["tokens_s"], rate), "incorrect throughput")
    return rate


def screens(folder, version, arms):
    runs = {k: read(folder / k / "metrics.json") for k in KEYS}
    first = runs["s0"]
    for k, r in runs.items():
        check(r["complete"] and not r["cpu"] and r["steps"] == 600, k)
        check(r["size"] + str(r["seed"]) == k and r["arms"] == arms, k)
        check(first["data"] == r["data"] and r["data"]["version"] == version, k)
        check(first["valid"] == r["valid"] and first["tokenizer"] == r["tokenizer"], k)
        check(r["packed"] == runs["s" + k[1]]["packed"], "different training batches " + k)
        check(r["cfg"] == runs[k[0] + "0"]["cfg"], "different config " + k)
        models = r["models"]
        for a in arms:
            throughput(models[a], r["targets"])
            check(models[a]["parameters"] <= models.get("legacy", models["gated"])["parameters"], "parameter cap")
        models["ema"] = r["ema"]
    check(len({r["packed"] for r in runs.values()}) == 3, "repeated seed data")
    return runs


def quality(runs, arms):
    def rows():
        for size in ("all", "s", "m", "l"):
            pairs = [r["models"] for k, r in runs.items() if size == "all" or k[0] == size]
            for a in arms + ["ema"]:
                def diff(step, key):
                    return [p[a][step][key] - p["gated"][step][key] for p in pairs]
                acc = diff("600", "accuracy")
                speed = "—" if a == "ema" else "{:+.1%}".format(
                    mean(p[a]["tokens_s"] / p["gated"]["tokens_s"] - 1 for p in pairs))
                yield [size.upper(), a, f'{mean(p[a]["600"]["accuracy"] for p in pairs):.2%}',
                       f'{100 * mean(diff("300", "accuracy")):+.2f}', f"{100 * mean(acc):+.2f}",
                       "—" if a == "gated" else f'{sum(d > 0 for d in acc)}/{len(acc)}',
                       f'{mean(p[a]["600"]["bpc_answers"] for p in pairs):.4f}',
                       f'{mean(diff("600", "bpc_answers")):+.4f}', speed]
    return table(["Size", "Variant", "Acc. 600", "Δ pp 300", "Δ pp 600", "Acc. wins",
                  "Answer BPC 600", "Δ BPC 600", "Δ targets/s"], rows())


def logic(folder, runs):
    probes = {k: read(folder / ("logic-" + k) / "refine.json") for k in KEYS}
    for k, p in probes.items():
        prefix = p["prefix"]
        check(prefix["size"] + str(prefix["seed"]) == k and prefix["steps"] == 600, k)
        check(prefix["packed"] == runs[k]["packed"] and prefix["tokens"] == runs[k]["targets"], k)
        check(prefix["data"] == runs[k]["data"] and prefix["tokenizer"] == runs[k]["tokenizer"], k)
        settings = p["settings"]
        check(settings["steps"] == 96 and settings["panel_limit"] is None, k)
        check(settings["device"] == "cuda" and settings["max_new"] == 32, k)
        check(settings["seed"] == prefix["seed"] and p["workspace_dataset"] == "0.25.0", k)
        for key in ("groups_sha256", "bench_sha256", "tokenizer_sha256"):
            check(p[key] == probes["s0"][key], key)
        check(p["plan_sha256"] == probes["s" + k[1]]["plan_sha256"], k)
        control, contrast = (p["arms"][a] for a in ("control", "contrast"))
        check(control["training"]["budget"] == contrast["training"]["budget"], k)
        for arm in p["arms"].values():
            check((arm["synthetic"]["whole"]["total"], arm["polar"]["total"], arm["rest"]["total"])
                  == (192, 68, 857), "incomplete panel " + k)

    def rows():
        for size in ("all", "s", "m", "l"):
            group = [p for k, p in probes.items() if size == "all" or k[0] == size]
            for label in ("baseline", "control", "contrast"):
                values = [p["arms"][label] for p in group]
                yield [size.upper(), label,
                       f'{mean(m["synthetic"]["whole"]["rate"] for m in values):.2%}',
                       f'{mean(m["synthetic"]["forced_whole"]["rate"] for m in values):.2%}',
                       f'{mean(m["polar"]["yes"]["passed"] for m in values):.2f}',
                       f'{mean(m["polar"]["no"]["passed"] for m in values):.2f}',
                       f'{mean(m["rest"]["passed"] for m in values):.2f}',
                       f'{mean(m["polar"]["passed"] + m["rest"]["passed"] for m in values):.2f}']
    ref = probes["s0"]["arms"]["baseline"]["polar"]
    summary = table(["Size", "Refinement", "All 3 exact", "All 3 forced", f'Yes / {ref["yes"]["total"]}',
                     f'No / {ref["no"]["total"]}', "Other / 857", "All / 925"], rows())
    synthetic = []
    for arm in ("baseline", "control", "contrast"):
        tests = [p["arms"][arm]["synthetic"] for p in probes.values()]
        labels = [sum(t["by_label"][key]["passed"] for t in tests) for key in ("yes", "no", "unknown")]
        synthetic.append([arm, *labels, sum(t["yes_no_pair"]["passed"] for t in tests),
                          sum(t["whole"]["passed"] for t in tests)])
    counts = table(["Refinement", "Yes", "No", "Unknown", "Both yes and no", "All three"], synthetic)
    return summary + "\n\nSynthetic counts out of 1,728 per column across nine runs.\n\n" + counts


def timing(folder):
    variants = ["control", "fused", "chunked", "compile", "fused+compile"]
    rows = []
    for s in "sml":
        lines = (folder / ("speed-" + s + ("-fixed" if s in "sm" else "")) / "timing.jsonl").read_text(encoding="utf-8").splitlines()
        records = [r for r in map(json.loads, lines) if "repeat" in r]
        check(len(records) == 4 * len(variants), "missing timing rows " + s)
        for key in ("batches_sha256", "initial_weights_sha256", "valid_targets", "gpu", "steps", "warmup"):
            check(len({r[key] for r in records}) == 1, key)
        index = {(r["variant"], r["repeat"]): r for r in records}
        for v in variants:
            times, speed, memory, cold, loss = [], [], [], [], []
            for i in range(1, 5):
                m, c = index[v, i], index["control", i]
                check(m["size"] == s and m["device"] == "cuda" and m["dataset"] == "0.25.0", s)
                check(m["steps"] == 40 and m["warmup"] == 6 and m["seed"] == 7, s)
                check(math.isclose(m["tokens_per_s"], m["valid_targets"] / m["elapsed_s"]), s)
                times.append(m["ms_per_step"])
                speed.append(c["elapsed_s"] / m["elapsed_s"] - 1)
                memory.append(m["peak_allocated_bytes"] / c["peak_allocated_bytes"] - 1)
                cold.append(m["cold_step_s"])
                loss.append(abs(m["last_loss"] - c["last_loss"]))
            rows.append([s.upper(), v, f"{median(times):.2f}", f"{median(speed):+.1%}",
                         f"{min(speed):+.1%} … {max(speed):+.1%}", f"{median(memory):+.1%}",
                         f"{cold[0]:.1f}", f"{max(loss):.5f}"])
    return table(["Size", "Implementation", "ms/step", "Δ targets/s", "Range", "Δ peak bytes",
                  "First step (s)", "Max abs. Δ loss"], rows)


def sat_effect(runs):
    rows = []
    for size in ("all", "s", "m", "l"):
        group = {k: r["models"] for k, r in runs.items() if size == "all" or k[0] == size}
        diff = {}
        for k, m in group.items():
            trial, base = m["sat_lr"], m["higher_lr"]
            check(trial["rates"] == base["rates"], "unequal peak learning rates " + k)
            diff[k] = 100 * (trial["600"]["accuracy"] - base["600"]["accuracy"])
        bpc = mean(m["sat_lr"]["600"]["bpc_answers"] - m["higher_lr"]["600"]["bpc_answers"]
                   for m in group.values())
        rate = mean(m["sat_lr"]["tokens_s"] / m["higher_lr"]["tokens_s"] - 1 for m in group.values())
        worst = min(diff, key=diff.get)
        rows.append([size.upper(), f"{mean(diff.values()):+.2f}", f"{mean(d > 0 for d in diff.values()):.1%}",
                     f"{worst} ({diff[worst]:+.2f})", f"{bpc:+.4f}", f"{rate:+.1%}"])
    return table(["Size", "Δ accuracy (pp)", "Win rate", "Worst pair (pp)", "Δ BPC", "Δ targets/s"], rows)


def compilation(reference, pairs):
    rows = []
    for size in ("all", "s", "m", "l"):
        speed, acc, bpc, elapsed, crossing = [], [], [], [], []
        rerun = []
        for k, r in pairs.items():
            if size != "all" and k[0] != size:
                continue
            for key in ("packed", "targets", "data", "tokenizer", "valid", "cfg"):
                check(r[key] == reference[k][key], "mismatched replication " + k)
            base, trial = (r["models"][a] for a in ("gated", "compiled"))
            check(base["rates"] == trial["rates"], "different rates")
            speed.append(trial["tokens_s"] / base["tokens_s"] - 1)
            acc.append(trial["600"]["accuracy"] - base["600"]["accuracy"])
            rerun.append(base["600"]["accuracy"] - reference[k]["models"]["gated"]["600"]["accuracy"])
            bpc.append(trial["600"]["bpc_answers"] - base["600"]["bpc_answers"])
            seconds = [sum(w["seconds"] for w in m["windows"]) for m in (base, trial)]
            elapsed.append(seconds[1] / seconds[0] - 1)
            saved = sum(x["seconds"] - y["seconds"] for x, y in
                        zip(base["windows"][1:], trial["windows"][1:], strict=True)) / 570
            if saved > 0:
                crossing.append(max(0, 600 + (seconds[1] - seconds[0]) / saved))
        rows.append([size.upper(), f"{mean(speed):+.1%}", f"{mean(elapsed):+.1%}",
                     f"{median(crossing):.0f}" if len(crossing) == len(speed) else "—",
                     f"{100 * mean(acc):+.2f}", f"{mean(bpc):+.4f}", f"{sum(x > 0 for x in acc)}/{len(acc)}",
                     f"{100 * mean(map(abs, acc)):.2f}", f"{100 * mean(map(abs, rerun)):.2f}"])
    return table(["Size", "Warm Δ targets/s", "Δ 600-step time", "Break-even step",
                  "Δ accuracy (pp)", "Δ answer BPC", "Acc. wins", "Abs. Δ pp", "Rerun abs. Δ pp"], rows)


def costs():
    records = read(ROOT / "costs.json")
    labels = ["First screen", "Logic and timing", "S/M timing retry", "Six languages", "Compiled prefixes"]
    rows = [[label, r["launch"], r["leases"], f'${r["launcher_usd"]:.4f}', f'${r["billed_usd"]:.3f}']
            for label, r in zip(labels, records, strict=True)]
    rows.append(["Total", "", sum(r["leases"] for r in records),
                 f'${sum(r["launcher_usd"] for r in records):.4f}', f'${sum(r["billed_usd"] for r in records):.3f}'])
    return table(["Study", "Local launch ID", "Rentals", "Launcher estimate", "Vast.ai charges"], rows)


def render():
    folder = ROOT / "results"
    runs = screens(folder, "0.25.0", ARMS)
    followup = screens(ROOT / "results026", "0.26.0", FOLLOWUP)
    compiled = screens(ROOT / "compiled026", "0.26.0", ["gated", "compiled"])
    return "\n\n".join([
        "# Paired results on 0.25.0 and 0.26.0",
        "Generated by `python -m experiments.gated.analyze`. [Protocol and conclusions](README.md).",
        "## Training prefixes on 0.25.0",
        "All deltas use Value + Gated as reference. Higher exact accuracy and lower answer bits per "
        "character are better. Wins count positive paired accuracy differences. EMA reuses the control.",
        quality(runs, ARMS),
        "## Replication on 0.26.0",
        "Six languages, a new tokenizer and newly packed data. sat_lr combines SAT with 1.2× LR. "
        "Only compare within this table.",
        quality(followup, FOLLOWUP),
        "## Isolating SAT at the higher rate",
        "Both arms use 1.2× the configured learning rate. Compare sat_lr against higher_lr at step 600. "
        "This isolates the effect of replacing scalar Value interpolation within the parameter ceiling.",
        sat_effect(followup),
        "## Compiled decoder on 0.26.0",
        "Paired with eager training at the original rate. Time includes the first training window and "
        "excludes validation and data preparation. The median break-even step extrapolates the measured "
        "time saved per step after step 30. A dash means some pairs did not save time. "
        "The final columns are mean absolute accuracy differences in percentage points, first for "
        "compilation in these pairs and then for the two eager controls trained on different machines.",
        compilation(followup, compiled),
        "## Counterfactual refinement",
        "Mean checks passed per run on the four-language benchmark with a 32-token cap. "
        "The synthetic columns require all three replies, either exact or chosen among three candidates.",
        logic(folder, runs),
        "## Training speed",
        "Medians of four paired repeats. Negative memory change saves allocated GPU memory. "
        "The first cold step includes any compilation. Loss is the largest absolute final-step difference.",
        timing(folder),
        "## Cost",
        "Provider totals are a post-shutdown snapshot of the charges for these rental IDs, including "
        "failed attempts. The launcher estimates running compute time. The shared account also had "
        "unrelated jobs, so its balance change would overstate this study's cost.",
        costs(),
    ]) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    path = ROOT / "results.md"
    result = render()
    if parser.parse_args().check:
        check(path.read_text(encoding="utf-8") == result, "results.md is stale")
    else:
        path.write_text(result, encoding="utf-8", newline="\n")
