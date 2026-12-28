"""Generate the tables in results.md from the audited runs."""

from statistics import mean


NAMES = {"q": "Qwen3", "packed": "Packed", "value1": "Value", "parallel": "Parallel"}
METRICS = {"reasoning": "Reasoning /125", "count": "Count /30", "belief": "Belief /28", "logic": "Logic /12",
           "para_seen": "Seen /80", "para_new": "New /240", "grounding": "Grounding /66"}
LANGS = {"bench_en": "EN /146", "bench_es": "ES /116", "bench_pl": "PL /116", "bench_uk": "UK /117"}


def table(header, rows):
    def line(items):
        return "| " + " | ".join(str(item) for item in items) + " |"
    out = [line(header), line(["---"] + ["---:"] * (len(header) - 1))]
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"Bad columns in {row}")
        out.append(line(row))
    return "\n".join(out)


def screens(data):
    rows = []
    for arm in next(iter(data.values()))["values"]:
        row = [arm]
        for r in data.values():
            v = r["values"][arm]
            speed = r["changes"].get(f"{arm}-q", {}).get("speed", 0.)
            row.append(f"{v['valid']:.2f}% · {v['answer_bpc']:.4f} · {speed:+.1f}%")
        rows.append(row)
    return table(["Arm", "S", "M", "L"], rows)


def paired(runs, arm, metric, control):
    return [r["changes"][f"{arm}-{control}"][metric] for r in runs]


def report(result):
    full, extra = result["full"], result["followup"]
    final, delta, seeds, timings, thresholds, prefixes, details, langs, rank = ([] for _ in range(9))
    small = []
    for size, data in result["timing"].items():
        v, change = data["values"], data["changes"]["packed-q"]
        small.append([size.upper(), f"{v['q']['parameters']:,}", f"{v['q']['targets_s']:,.0f}",
                      f"{v['packed']['targets_s']:,.0f}", f"{change['speed']:+.1f}%"])
    for size, summary in full.items():
        comparison = extra[size]
        tag = size.upper()
        for arm, name in NAMES.items():
            parallel = arm == "parallel"
            group = comparison if parallel else summary
            runs = group["runs"]
            v = group["values"][arm]
            label = f"{tag} · {name}"
            final.append([label, f"{v['parameters']:,}", f"{v['probe']:.2f}%", f"{v['bench']:.1f}",
                          f"{v['all']:.1f}", f"{v['corpus']:.2f}%", f"{v['ended']:.1f}"])
            details.append([label] + [f"{v[k]:.1f}" for k in METRICS])
            langs.append([label] + [f"{v[k]:.1f}" for k in LANGS] + [f"{v['uk']:.2f}%"])
            seeds.append([label] + [f"{r['values'][arm]['probe']:.2f}% · {r['values'][arm]['bench']}"
                                    f" · {r['values'][arm]['all']}" for r in runs])
            if parallel:
                p = group["prefix"]
                prefixes.append([label, f"{p['native']:,.0f}", f"{p['candidate']:,.0f}", f"{p['speed']:+.1f}%",
                                 f"{result['screen'][size]['changes']['parallel-packed']['speed']:+.1f}%"])
            else:
                speed = group["changes"].get(f"{arm}-q", {}).get("speed", 0.)
                time = group["changes"].get(f"{arm}-q", {}).get("time", 0.)
                timings.append([label, f"{v['targets_s']:,.0f}", f"{speed:+.1f}%", f"{v['text_seconds']/60:.2f}",
                                f"{v['chat_seconds']/60:.2f}", f"{time:+.1f}%"])
            first = [next((i for i, stage in enumerate(r["curves"][arm], 1) if stage["probe"] >= 60), None)
                     for r in runs]
            met = [i for i in first if i is not None]
            seconds = [r["curves"][arm][i-1]["seconds"] for r, i in zip(runs, first, strict=True) if i is not None]
            thresholds.append([label, " / ".join(str(i or "–") for i in first),
                               f"{mean(seconds)/60:.2f}" if met and not parallel else "–"])
            if arm == "q":
                continue
            for control in (("q",) if arm == "packed" else ("q", "packed")):
                key = f"{arm}-{control}"
                change, wins = group["changes"][key], group["wins"][key]
                contrast = label + " vs " + NAMES[control]
                delta.append([contrast, f"{change['probe']:+.2f}", f"{change['bench']:+.1f}", f"{change['all']:+.1f}",
                              f"{change['core_gained']:.1f} / {change['core_lost']:.1f}",
                              " / ".join(str(wins[k]) for k in ("probe", "bench", "all"))])
                if control == "q":
                    rank.append([contrast] + [f"{mean(paired(runs[1:], arm, k, control)):+.2f}"
                                              for k in ("probe", "bench", "all")])
    combined = []
    development = []
    for arm, name in NAMES.items():
        pools = extra if arm == "parallel" else full
        rows = [r["values"][arm] for group in pools.values() for r in group["runs"]]
        rate, time = "–", "–"
        if arm in ("packed", "value1"):
            effects = [r["changes"][arm + "-q"] for group in full.values() for r in group["runs"]]
            rate = f"{mean(e['speed'] for e in effects):+.1f}%"
            time = f"{mean(e['time'] for e in effects):+.1f}%"
        combined.append([name, f"{mean(r['probe'] for r in rows):.2f}%", f"{mean(r['bench'] for r in rows):.1f}",
                         f"{mean(r['all'] for r in rows):.1f}", rate, time])
    for size, data in full.items():
        for epoch in (1, 5, 9, 10):
            i = epoch - 1
            q, packed, value = (mean(r["curves"][key][i]["probe"] for r in data["runs"])
                                for key in ("q", "packed", "value1"))
            mix = mean(r["mix"][i] for r in data["runs"])
            development.append([size.upper(), epoch, f"{q:.2f}%", f"{packed:.2f}%", f"{value:.2f}%",
                                f"{value-packed:+.2f}", f"{mix:.3f}"])
    follow = []
    for size, data in result["pair"].items():
        for key, values in data["values"].items():
            diff = data["changes"][key + "-q"]
            prefix = data["prefix"][key]
            follow.append([f"{size.upper()} · {key}", f"{values['probe']:.2f}%", values["bench"], values["all"],
                           f"{diff['probe']:+.2f}", f"{diff['bench']:+d}", f"{diff['all']:+d}",
                           f"{prefix['q']['speed']:+.1f}%", f"{prefix['packed']['speed']:+.1f}%"])
    targets = ", ".join(f"{r['targets']:,}" for r in full["s"]["runs"])
    sections = [
        "# Decoder comparison on 0.23.0",
        "Three sizes, three seeds and ten text epochs followed by the chat phase. "
        f"Each arm saw {targets} loss targets for seeds 0, 1 and 2, respectively. "
        "The [protocol](README.md) defines the controls and selection criteria. "
        "Every table below is generated from the [audited results](results/summary.json).",
        "## One decision across sizes",
        "Keep **Packed Qwen3** for new training at every size. It reduces training time. "
        "No architectural change improved both final chat accuracy and the benchmark consistently "
        "across S, M and L. [Value](#when-value-helps) led on both measures at L.",
        "Each of the nine size and seed pairs has equal weight. Speed and update time compare matched "
        "runs to the native implementation. Parallel has paired timing only on a short prefix.",
        table(["Decoder", "Exact chat", "Core /495", "All /881", "Δ targets/s", "Δ update time"], combined),
        "![Chat accuracy and final benchmark differences by seed](curves.png)",
        "## Final quality",
        "Probe is exact chat answer accuracy averaged over four languages. Core and All count "
        "passed greedy checks. Corpus is the same held-out split in record format. Ended counts "
        "turns that emitted the expected stop token. All columns are means over seeds.",
        table(["Size · decoder", "Parameters", "Probe", "Core /495", "All /881", "Corpus", "Ended /881"], final),
        "## Paired differences",
        "Probe changes are percentage points. Gained and lost count core checks that changed outcome "
        "on the same seed. Wins count positive differences in probe, core and all checks out of three. "
        "The 881 checks overlap in prompts and facts. Small differences with mixed signs across "
        "seeds need replication.",
        table(["Comparison", "Δ probe, pp", "Δ core", "Δ all", "Core gained / lost", "Wins, probe / core / all"], delta),
        "## Training speed",
        "Text targets per second exclude padding and the first 20 steps. Minutes include all text "
        "updates and the separate chat phase, which also includes chat data preparation. "
        "The last column compares their summed times against the native control. "
        "Percentages average within-host ratios. Evaluation and checkpoint transfers are excluded.",
        table(["Size · decoder", "Targets/s", "Δ rate", "Text min", "Chat min", "Δ time"], timings),
        "Parallel ran separately. Only the 80 measured updates in its local 100-step comparison "
        "are paired with native. Its contrast to Packed uses the first 360-step screen, excluding 10 "
        "warm-up updates. Neither column is a full training time comparison.",
        table(["Size · decoder", "Qwen3 targets/s", "Parallel targets/s", "Δ rate", "vs Packed in screen"], prefixes),
        "### Smaller shapes",
        "Only short timings were collected at these sizes. No final benchmark or quality comparison.",
        table(["Size", "Parameters", "Qwen3 targets/s", "Packed targets/s", "Δ rate"], small),
        "## Learning speed",
        "First observed epoch with at least 60% exact held-out chat answers. This descriptive threshold "
        "was chosen after the first results. A dash means no crossing or no paired timing. "
        "Minutes average only seeds that crossed. Checkpoints are one epoch apart.",
        table(["Size · decoder", "Epoch by seed 0 / 1 / 2", "Mean update min"], thresholds),
        "## When Value helps",
        "Exact chat accuracy and mean learned interpolation coefficient across later layers and seeds. "
        "The coefficient starts at 0.5. Epoch 10 combines the last text epoch and the chat phase, "
        "so their individual effects cannot be separated.",
        table(["Size", "Epoch", "Qwen3", "Packed", "Value", "Value vs Packed, pp", "Mean coefficient"],
              development),
        "## Skills and generalization",
        "Reasoning groups why, plan, predict, relation, measure, space and time. "
        "Seen and New use different wordings of the same facts. Entries are mean passed checks.",
        table(["Size · decoder", *METRICS.values()], details),
        "### Language breakdown",
        "Core checks per language, with Ukrainian held-out exact chat accuracy in the last column.",
        table(["Size · decoder", *LANGS.values(), "UK probe"], langs),
        "## Seed sensitivity",
        "Each seed shows exact chat accuracy, passed core checks out of 495 and total passes out of 881.",
        table(["Size · decoder", "Seed 0", "Seed 1", "Seed 2"], seeds),
        "The screen used seed 0. Here are the mean differences on seeds 1 and 2 only.",
        table(["Comparison", "Δ probe, pp", "Δ core", "Δ all"], rank),
        "## Candidate selection",
        "Each cell gives validation exact answers, answer bits per character (lower is better) and "
        "training rate change against native on the same host. Both screens used seed 0 for 360 "
        "updates. These are early learning comparisons.",
        screens(result["screen"]),
        "### Combination screen",
        screens(result["mix"]),
        "## Combinations after ten epochs",
        "Exploratory results on seed 1 only. Final quality differences are against Qwen3 with seed 1. "
        "Rates are paired within the same GPU across steps 21–100 only.",
        table(["Arm", "Exact chat", "Core /495", "All /881", "Δ chat, pp", "Δ core", "Δ all",
               "Rate vs Qwen3", "Rate vs Packed"], follow),
    ]
    return "\n\n".join(sections) + "\n"
