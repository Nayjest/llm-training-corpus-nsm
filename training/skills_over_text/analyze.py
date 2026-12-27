"""Skills over text: the tables and figures of the 84 runs of
training/skills-over-text.md, by its decision rules (section 4).

    python -m training.skills_over_text.analyze

Reads the finished runs of the launch (run.json and metrics.jsonl) and
writes `results.md` and `figures/` next to this file. Every number is of
the final model, from its last evaluation:

- natural text: every record type but `symbolic`, pooled over the four
  languages; bits per character of valid, answers right of valid and of
  probe;
- number answers: the natural answers whose line says a number, in
  digits or in words, valid and probe pooled (`evaluate.number_sums`);
  and the natural records by the numbers they hold (`digits`, `words`
  for numbers in words only, `none`), each with its bits per character
  and answers right;
- skills: each kind's 512 held-out records, greedy and exact; a skill
  passes at 90%. "Skills" counts the 79 kinds in digits, "words" the 15
  kinds in words of the `words` arms; "forgot" counts the digit kinds at
  90% at some evaluation and below at the end; records at the first pass
  are the records of that kind the run had trained when it first passed.

An arm is compared with the text-only control of its size and text
epochs seed by seed (a seed starts from the same weights in every arm).

The chat runs of stage 6 evaluate last at the end of the main phase,
before their chat phase, so their rows in the stage tables are of that
model. Their models asked in the chat template, after the phase and
before it, come from `chat_eval.py` and `training.bench --chat` through
each run's summary.json.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from training.common import RUNS, read_json  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
PREFIXES = ("2026-12-18_qwen3-", "2026-12-20_qwen3-")
SYMBOLIC = "symbolic"
PASS = 0.9

STAGES = {
    "1. How much: records a skill, S, 10 epochs of text": [
        "qwen3-s-text", "qwen3-s-r8k", "qwen3-s-r32k", "qwen3-s-r128k"],
    "1. Twice the text: S, 20 epochs": ["qwen3-s-text-e20", "qwen3-s-r32k-e20"],
    "1. Size XS, 10 epochs": ["qwen3-xs-text", "qwen3-xs-r8k", "qwen3-xs-r32k", "qwen3-xs-r128k"],
    "2. When: 32,000 records a skill, S, 10 epochs": [
        "qwen3-s-r32k", "qwen3-s-r32k-rising", "qwen3-s-r32k-late", "qwen3-s-r32k-blocks",
        "qwen3-s-r32k-ordered", "qwen3-s-r32k-gated"],
    "3. Notation: digits and words, S, 10 epochs": [
        "qwen3-s-r8k-words", "qwen3-s-r32k-words", "qwen3-s-r128k-words"],
    "3. Scrambled controls: every answer wrong": ["qwen3-s-r32k-scr", "qwen3-s-r32k-words-scr"],
    "4. The recipe: every stage's winner in one arm, S, 20 epochs": [
        "qwen3-s-text-e20", "qwen3-s-r32k-e20", "qwen3-s-r32k-e20-words-gated", "qwen3-s-r128k-e20-words-gated"],
    "5. More text: the 128k recipe at 20, 30 and 40 epochs, S": [
        "qwen3-s-text-e20", "qwen3-s-text-e30", "qwen3-s-text-e40", "qwen3-s-r128k-e20-words-gated",
        "qwen3-s-r128k-e30-words-gated", "qwen3-s-r128k-e40-words-gated"],
    "6. The chat model: the 30-epoch recipe in three layouts, then a chat phase, S (before the phase)": [
        "qwen3-s-c-text-e30", "qwen3-s-c-r128k-e30-words-gated"],
}
ARMS = list(dict.fromkeys(a for arms in STAGES.values() for a in arms))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "svg.hashsalt": "nsm", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2, "figure.dpi": 100})


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", dpi=160, metadata={"Software": None})
    plt.close(fig)


# ---------------------------------------------------------------- loading

def pooled(sums: dict, splits: tuple[str, ...], keep) -> dict:
    """bpc and answers right of the rows of `splits` whose name `keep` accepts;
    a row is [bits of text, bits of answers, chars of text, chars of answers,
    answers, right]."""
    s = [0.0] * 6
    for key, row in sums.items():
        split, name = key.split("/", 1)
        if split in splits and keep(name):
            s = [a + b for a, b in zip(s, row)]
    chars = s[2] + s[3]
    return {"bpc": (s[0] + s[1]) / chars if chars else math.nan,
            "acc": s[5] / s[4] if s[4] else math.nan}


def evaluations(path: Path) -> list[dict]:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if '"kind": "eval"' in line[:40]:
                out.append(__import__("json").loads(line))
    return [e for e in out if "types" in e]


def one(run_dir: Path) -> dict | None:
    info = read_json(run_dir / "run.json")
    if info.get("status") != "done":
        return None
    evals = evaluations(run_dir / "metrics.jsonl")
    last = evals[-1]
    types, numbers = last["types"], last.get("numbers", {})
    natural = lambda name: name != SYMBOLIC  # noqa: E731
    r = {"arm": Path(info["config_file"]).stem, "seed": info["seed"], "steps": info["steps"],
         "gpu_minutes": info.get("train_seconds", 0) / 60, "parameters": info["parameters"]["total"],
         "valid_bpc": pooled(types, ("valid",), natural)["bpc"],
         "valid_acc": pooled(types, ("valid",), natural)["acc"],
         "probe_acc": pooled(types, ("probe",), natural)["acc"]}
    for group in ("digits", "words", "none"):
        p = pooled(numbers, ("valid", "probe"), lambda name, g=group: name == g)
        r[f"{group}_bpc"], r[f"{group}_acc"] = p["bpc"], p["acc"]
    r["number_acc"] = pooled(numbers, ("valid", "probe"), lambda name: name == "number answers")["acc"]
    for split in ("valid", "probe"):        # apart: the skill stream drew the probe's held-out facts
        r[f"number_{split}"] = pooled(numbers, (split,), lambda name: name == "number answers")["acc"]
    r["probe_arithmetic"] = pooled(types, ("probe",), lambda name: name == "arithmetic")["acc"]
    skills = last.get("skills")
    if skills:
        acc = skills["accuracy"]
        digit = {k: v for k, v in acc.items() if not k.endswith("_words")}
        words = {k: v for k, v in acc.items() if k.endswith("_words")}
        r["skills"] = sum(v >= PASS for v in digit.values())
        r["words"] = sum(v >= PASS for v in words.values()) if words else None
        r["accuracy"] = acc
        first: dict[str, int | None] = {}
        for e in evals:
            for k, v in e.get("skills", {}).get("accuracy", {}).items():
                if v >= PASS and k not in first:
                    first[k] = e["skills"].get("records", {}).get(k)
        r["first_records"] = first
        r["forgot"] = sorted(k for k in first if k in digit and digit[k] < PASS)
    r.update(in_chat(run_dir / "eval" / f"d{info['dataset']['version']}" / "summary.json"))
    return r


def in_chat(path: Path) -> dict:
    """A chat run's model asked in the chat template (`chat_eval` and `training.bench --chat`):
    `chat_*` of its final model, after the chat phase, and `chat_best_*` of its best epoch, before it."""
    s = read_json(path) if path.exists() else {}
    natural = lambda name: name != SYMBOLIC  # noqa: E731
    r = {}
    for end, name in (("", "chat"), ("_best", "chat_best")):
        types, numbers = s.get(f"chat_types{end}"), s.get(f"chat_numbers{end}")
        if types:
            r[f"{name}_valid_bpc"] = pooled(types, ("valid",), natural)["bpc"]
            r[f"{name}_valid_acc"] = pooled(types, ("valid",), natural)["acc"]
            r[f"{name}_probe_acc"] = pooled(types, ("probe",), natural)["acc"]
            r[f"{name}_number_acc"] = pooled(numbers, ("valid", "probe"), lambda n: n == "number answers")["acc"]
        skills = s.get(f"skills_chat{end}")
        if skills:
            acc = skills["accuracy"]
            r[f"{name}_skills"] = sum(v >= PASS for k, v in acc.items() if not k.endswith("_words"))
            r[f"{name}_words"] = sum(v >= PASS for k, v in acc.items() if k.endswith("_words"))
            r[f"{name}_accuracy"] = acc
        bench = s.get(f"bench_chat{end}")
        if bench:
            r[f"{name}_bench"] = bench["all"]["passed"]
            r[f"{name}_bench_total"] = bench["all"]["total"]
    return r


def load() -> dict[str, dict[int, dict]]:
    found: dict[str, dict[int, dict]] = defaultdict(dict)
    for run_dir in sorted(d for prefix in PREFIXES for d in RUNS.glob(f"{prefix}*_d0.15.0_s*")):
        r = one(run_dir)
        if r:
            found[r["arm"]][r["seed"]] = r
    return found


def control_of(arm: str) -> str:
    """The text-only control of an arm's model (`xs`, `s`, or `s-c` for the chat model) and text epochs."""
    model = re.match(r"qwen3-(xs|s-c|s)-", arm)[1]
    epochs = re.search(r"-e(\d+)", arm)
    return f"qwen3-{model}-text-e{epochs[1]}" if epochs else f"qwen3-{model}-text"


def scrambled_of(arm: str) -> str | None:
    return {"qwen3-s-r32k": "qwen3-s-r32k-scr", "qwen3-s-r32k-words": "qwen3-s-r32k-words-scr"}.get(arm)


# ---------------------------------------------------------------- numbers

def mean(xs) -> float:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return statistics.mean(xs) if xs else math.nan


def paired(R: dict, arm: str, other: str, key: str, scale: float) -> list[float]:
    return [scale * (R[arm][s][key] - R[other][s][key]) for s in sorted(R.get(arm, {}))
            if s in R.get(other, {})]


def pm(xs: list[float], places: int) -> str:
    if not xs:
        return ""
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return f"{mean(xs):+.{places}f} ± {sd:.{places}f}"


def arm_row(R: dict, arm: str) -> str:
    runs = list(R[arm].values())
    ctrl = control_of(arm)
    skills = [r["skills"] for r in runs if r.get("skills") is not None]
    words = [r["words"] for r in runs if r.get("words") is not None]
    forgot = [len(r["forgot"]) for r in runs if "forgot" in r]
    cells = [f"`{arm.removeprefix('qwen3-')}`", str(len(runs)), f"{mean([r['steps'] for r in runs]):,.0f}",
             f"{mean([r['gpu_minutes'] for r in runs]):.0f}",
             f"{mean(skills):.1f} ({min(skills)}–{max(skills)})" if skills else "",
             f"{mean(words):.1f}" if words else "", f"{mean(forgot):.1f}" if forgot else ""]
    if arm == ctrl:
        cells += [f"{mean([r['valid_bpc'] for r in runs]):.4f}", f"{100 * mean([r['valid_acc'] for r in runs]):.2f}",
                  f"{100 * mean([r['probe_acc'] for r in runs]):.2f}", f"{100 * mean([r['number_acc'] for r in runs]):.2f}"]
    else:
        cells += [pm(paired(R, arm, ctrl, "valid_bpc", 1000), 2), pm(paired(R, arm, ctrl, "valid_acc", 100), 1),
                  pm(paired(R, arm, ctrl, "probe_acc", 100), 1), pm(paired(R, arm, ctrl, "number_acc", 100), 1)]
    return "| " + " | ".join(cells) + " |"


def kept(R: dict, arm: str) -> bool:
    """Rule 1 of section 4: bpc at most +1.0 thousandths, answers at most -0.5 points."""
    ctrl = control_of(arm)
    return (mean(paired(R, arm, ctrl, "valid_bpc", 1000)) <= 1.0
            and mean(paired(R, arm, ctrl, "valid_acc", 100)) >= -0.5
            and mean(paired(R, arm, ctrl, "probe_acc", 100)) >= -0.5)


def tables(R: dict, alone: dict[str, float]) -> list[str]:
    md = ["# Skills over text: results (generated by analyze.py)", "",
          f"{sum(len(v) for v in R.values())} runs of the 84 done. The design and its rules: "
          "[../skills-over-text.md](../skills-over-text.md).", "",
          "Text-only controls show their absolute numbers; every other arm its paired difference from the "
          "control of its size and text epochs (mean ± sd over seeds): natural valid bits per character in "
          "thousandths, natural valid and probe answers and number answers in points.", ""]
    head = ("| arm | seeds | steps | GPU min | skills of 79 | words of 15 | forgot | valid bpc | valid answers "
            "| probe answers | number answers |")
    for title, arms in STAGES.items():
        arms = [a for a in arms if a in R]
        if not arms:
            continue
        md += [f"## {title}", "", head, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        md += [arm_row(R, a) for a in arms] + [""]
    md += ["## The text test (rule 1 of section 4)", "",
           "Arms that keep the text: " + ", ".join(
               f"`{a.removeprefix('qwen3-')}`" for a in ARMS if a in R and a != control_of(a) and kept(R, a)), ""]
    md += chat_table(R)
    md += ["## Transfer: an arm minus its scrambled control, and minus text alone, by seed", "",
           "| arm | against | number answers, points by seed | mean | digits / words / none records: answers, points "
           "| their bpc, thousandths |", "|---|---|---|---:|---|---|"]
    for arm in ("qwen3-s-r32k", "qwen3-s-r32k-words", "qwen3-s-r128k", "qwen3-s-r128k-words",
                "qwen3-s-r32k-scr", "qwen3-s-r32k-words-scr", "qwen3-s-r32k-e20", "qwen3-s-r32k-e20-words-gated",
                "qwen3-s-r128k-e20-words-gated", "qwen3-s-r128k-e30-words-gated", "qwen3-s-r128k-e40-words-gated"):
        for other in filter(None, (scrambled_of(arm), control_of(arm))):
            if arm not in R or other not in R:
                continue
            gain = paired(R, arm, other, "number_acc", 100)
            accs = " / ".join(f"{mean(paired(R, arm, other, f'{g}_acc', 100)):+.1f}" for g in ("digits", "words", "none"))
            bpcs = " / ".join(f"{mean(paired(R, arm, other, f'{g}_bpc', 1000)):+.2f}" for g in ("digits", "words", "none"))
            md.append(f"| `{arm.removeprefix('qwen3-')}` | `{other.removeprefix('qwen3-')}` | "
                      f"{', '.join(f'{x:+.1f}' for x in gain)} | {mean(gain):+.1f} | {accs} | {bpcs} |")
    md += [""]
    md += ["## Number answers by split", "",
           "The skill stream drew the facts the probe holds out of the text (3 + 4, 2 + 6, 6 × 7 and their "
           "inverses), in digits and in words: it kept only nsm's own split. So the probe's number answers of "
           "an arm with skills partly recall those facts; valid's do not hold them. An arm minus text alone, "
           "points, mean ± sd over seeds; probe arithmetic is right answers of the control and of the arm.", "",
           "| arm | valid number answers | probe number answers | probe arithmetic |", "|---|---:|---:|---|"]
    for arm in ("qwen3-s-r8k", "qwen3-s-r32k", "qwen3-s-r128k", "qwen3-s-r8k-words", "qwen3-s-r32k-words",
                "qwen3-s-r128k-words", "qwen3-s-r32k-scr", "qwen3-s-r32k-e20", "qwen3-s-r32k-e20-words-gated",
                "qwen3-s-r128k-e20-words-gated", "qwen3-s-r128k-e30-words-gated", "qwen3-s-r128k-e40-words-gated"):
        ctrl = control_of(arm)
        if arm not in R or ctrl not in R:
            continue
        arith = f"{100 * mean([r['probe_arithmetic'] for r in R[ctrl].values()]):.1f} → " \
                f"{100 * mean([r['probe_arithmetic'] for r in R[arm].values()]):.1f}"
        md.append(f"| `{arm.removeprefix('qwen3-')}` | {pm(paired(R, arm, ctrl, 'number_valid', 100), 1)} | "
                  f"{pm(paired(R, arm, ctrl, 'number_probe', 100), 1)} | {arith} |")
    md += [""]
    md += ["## Skills never passed, in any seed", ""]
    for arm in ("qwen3-s-r128k", "qwen3-s-r128k-words", "qwen3-xs-r128k", "qwen3-s-r128k-e20-words-gated",
                "qwen3-s-r128k-e30-words-gated", "qwen3-s-r128k-e40-words-gated"):
        if arm not in R:
            continue
        acc: dict[str, list[float]] = defaultdict(list)
        for r in R[arm].values():
            for k, v in r["accuracy"].items():
                acc[k].append(v)
        never = sorted((k for k, v in acc.items() if max(v) < PASS), key=lambda k: mean(acc[k]))
        md.append(f"- `{arm.removeprefix('qwen3-')}` ({len(R[arm])} seeds), {len(never)}: "
                  + ", ".join(f"`{k}` {mean(acc[k]):.2f}" for k in never))
    md += ["", "## Records at the first pass", "",
           "Records of a kind trained when it first passed 90%, over the digit kinds that passed; "
           "against the catalogue's 0.8M model alone (C1, canonical arm, 256 records a step, evaluated every "
           "250 steps, so at least 64,000), over the kinds both passed in at least two seeds.", "",
           "| arm | kinds passed (mean) | median records | 90th percentile | kinds also passed alone | "
           "records alone over records here, median (quartiles) |", "|---|---:|---:|---:|---:|---|"]
    for arm in ("qwen3-s-r8k", "qwen3-s-r32k", "qwen3-s-r128k", "qwen3-xs-r32k", "qwen3-xs-r128k",
                "qwen3-s-r32k-e20-words-gated", "qwen3-s-r128k-e20-words-gated", "qwen3-s-r128k-e30-words-gated",
                "qwen3-s-r128k-e40-words-gated"):
        if arm not in R:
            continue
        runs = list(R[arm].values())
        recs = sorted(v for r in runs for k, v in r["first_records"].items() if v and not k.endswith("_words"))
        ratios = []
        for k in runs[0]["accuracy"]:
            mine = [r["first_records"].get(k) for r in runs]
            mine = [x for x in mine if x]
            if len(mine) >= min(2, len(runs)) and k in alone:
                ratios.append(alone[k] / statistics.median(mine))
        q = statistics.quantiles(ratios, n=4) if len(ratios) > 1 else [math.nan] * 3
        md.append(f"| `{arm.removeprefix('qwen3-')}` | {len(recs) / len(runs):.1f} | {recs[len(recs) // 2]:,} | "
                  f"{recs[int(len(recs) * 0.9)]:,} | {len(ratios)} | {q[1]:.1f} ({q[0]:.1f}–{q[2]:.1f}) |")
    return md + [""]


def chat_table(R: dict) -> list[str]:
    """Stage 6 asked in the chat template: each arm's means, and the recipe minus text alone by seed."""
    arm, ctrl = "qwen3-s-c-r128k-e30-words-gated", "qwen3-s-c-text-e30"
    if arm not in R or ctrl not in R or "chat_valid_bpc" not in next(iter(R[arm].values())):
        return []
    md = ["## 6. The chat model asked in the chat template", "",
          "Both arms of stage 6 asked in the chat layout (`chat_eval.py`, `training.bench --chat`): the final "
          "model, after the chat phase, and the best epoch, before it (epoch 30 for the recipe, 28–29 for text "
          "alone). Natural text as above (bits per character in thousandths for the difference); skills of 79 "
          "and kinds in words of 15 at 90%; the bench's cases passed in chat. Means over seeds; the difference "
          "is paired by seed (mean ± sd).", "",
          "| model | arm | valid bpc | valid answers | probe answers | number answers | skills of 79 "
          "| words of 15 | bench in chat |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    cols = [("valid_bpc", 1000, 4), ("valid_acc", 100, 2), ("probe_acc", 100, 2), ("number_acc", 100, 2),
            ("skills", 1, 1), ("words", 1, 1), ("bench", 1, 1)]
    for name, when in (("chat", "after the chat phase"), ("chat_best", "before it")):
        if f"{name}_valid_bpc" not in next(iter(R[arm].values())):
            continue
        for a in (ctrl, arm):
            cells = []
            for key, scale, places in cols:
                xs = [r.get(f"{name}_{key}") for r in R[a].values()]
                xs = [x for x in xs if x is not None]
                k = 1 if key == "valid_bpc" else scale
                cells.append(f"{k * mean(xs):.{places}f}" if xs else "")
            md.append(f"| {when} | `{a.removeprefix('qwen3-')}` | " + " | ".join(cells) + " |")
        diff = []
        for key, scale, places in cols:
            d = [scale * (R[arm][s][f"{name}_{key}"] - R[ctrl][s][f"{name}_{key}"]) for s in sorted(R[arm])
                 if R[arm][s].get(f"{name}_{key}") is not None and R[ctrl].get(s, {}).get(f"{name}_{key}") is not None]
            diff.append(pm(d, 2 if key.endswith(("bpc", "acc")) else 1))
        md.append(f"| {when} | recipe minus text alone | " + " | ".join(diff) + " |")
    total = next(iter(R[arm].values())).get("chat_bench_total")
    return md + (["", f"The bench in chat has {total} cases."] if total else []) + [""]


def catalogue_alone() -> dict[str, float]:
    """Median records to 90% of each skill alone in the catalogue's C1 (canonical arm), where at
    least two seeds passed."""
    import json
    found: dict[str, list[int]] = defaultdict(list)
    for path in (HERE.parent.parent / "experiments" / "catalogue" / "results" / "c1").glob("c1_*_canonical_s*.json"):
        d = json.loads(path.read_text(encoding="utf-8"))
        if d["steps_to"]["0.9"]:
            found[d["skill"]].append(d["steps_to"]["0.9"] * d["config"].get("batch", 256))
    return {k: statistics.median(v) for k, v in found.items() if len(v) >= 2}


# ---------------------------------------------------------------- figure

LABEL = {"qwen3-s-r8k": "8k", "qwen3-s-r32k": "32k", "qwen3-s-r128k": "128k",
         "qwen3-s-r8k-words": "8k words", "qwen3-s-r32k-words": "32k words", "qwen3-s-r128k-words": "128k words",
         "qwen3-s-r32k-e20": "32k, 20 epochs", "qwen3-s-r32k-rising": "rising", "qwen3-s-r32k-late": "late",
         "qwen3-s-r32k-blocks": "blocks", "qwen3-s-r32k-ordered": "ordered", "qwen3-s-r32k-gated": "gated",
         "qwen3-xs-r8k": "XS 8k", "qwen3-xs-r32k": "XS 32k", "qwen3-xs-r128k": "XS 128k",
         "qwen3-s-r32k-e20-words-gated": "32k recipe", "qwen3-s-r128k-e20-words-gated": "128k recipe",
         "qwen3-s-r128k-e30-words-gated": "128k, 30 ep.", "qwen3-s-r128k-e40-words-gated": "128k, 40 ep."}
COLOR = {"digits": "#257de0", "words": "#00b894", "when": "#f47230", "xs": "#8a8a8a", "e20": "#191919"}
FAMILY = {"digits": "S, in digits", "words": "S, in digits and words", "when": "S, 32k, when (stage 2)",
          "e20": "S, 20–40 epochs; recipe: gated, words", "xs": "XS, in digits"}
OFFSET = {"qwen3-s-r32k": (-6, -3, "right"), "qwen3-s-r32k-words": (6, -9, "left"),
          "qwen3-s-r8k-words": (-6, 3, "right"), "qwen3-s-r8k": (6, -9, "left"),
          "qwen3-s-r32k-e20": (6, -12, "left"), "qwen3-xs-r32k": (6, -11, "left"),
          "qwen3-s-r32k-e20-words-gated": (-6, 4, "right"), "qwen3-s-r128k-e30-words-gated": (0, -13, "center"),
          "qwen3-s-r128k-e40-words-gated": (0, 7, "center"), "qwen3-xs-r8k": (-6, 3, "right")}


def family(arm: str) -> str:
    if arm.startswith("qwen3-xs"):
        return "xs"
    if re.search(r"-e\d+", arm):
        return "e20"
    if "words" in arm:
        return "words"
    if any(w in arm for w in ("rising", "late", "blocks", "ordered", "gated")):
        return "when"
    return "digits"


def figure(R: dict) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4))
    for arm, lab in LABEL.items():
        if arm not in R:
            continue
        ctrl = control_of(arm)
        x = mean(paired(R, arm, ctrl, "valid_bpc", 1000))
        y = mean([r["skills"] for r in R[arm].values()])
        a.scatter([x], [y], s=36, color=COLOR[family(arm)], zorder=4 if family(arm) == "digits" else 3,
                  edgecolor="white", linewidth=1.5)
        dx, dy, ha = OFFSET.get(arm, (6, 3, "left"))
        a.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8, color=INK, ha=ha)
    for fam, name in FAMILY.items():
        a.scatter([], [], s=36, color=COLOR[fam], label=name)
    a.legend(loc="lower right", fontsize=8)
    a.axvspan(-20, 1.0, color=GRID, alpha=0.6, linewidth=0)
    a.set_xlim(-20, 44)
    a.set_xlabel("natural valid bpc minus text alone (thousandths of a bit); grey: the text is kept")
    a.set_ylabel("skills passing at the end, of 79")
    a.set_title("What the skills cost the text")
    order = ["qwen3-s-r32k-scr", "qwen3-s-r32k-words-scr", "qwen3-s-r8k", "qwen3-s-r32k", "qwen3-s-r128k",
             "qwen3-s-r8k-words", "qwen3-s-r32k-words", "qwen3-s-r128k-words",
             "qwen3-s-r32k-e20-words-gated", "qwen3-s-r128k-e20-words-gated", "qwen3-s-r128k-e30-words-gated",
             "qwen3-s-r128k-e40-words-gated"]
    names = ["32k\nscr.", "32k w.\nscr.", "8k", "32k", "128k", "8k", "32k", "128k", "32k\n20", "128k\n20", "128k\n30",
             "128k\n40"]
    colors = [COLOR["xs"], COLOR["xs"]] + [COLOR["digits"]] * 3 + [COLOR["words"]] * 3 + [COLOR["e20"]] * 4
    for i, (arm, c) in enumerate(zip(order, colors)):
        if arm not in R:
            continue
        d = paired(R, arm, control_of(arm), "number_acc", 100)
        b.bar(i, mean(d), 0.7, color=c, zorder=2)
        b.scatter([i] * len(d), d, s=10, color=INK, zorder=3)
    b.axhline(0, color=INK2, linewidth=0.8)
    b.grid(axis="x", visible=False)
    b.set_xticks(range(len(order)), names, fontsize=8)
    b.set_ylabel("number answers minus text alone (points)")
    b.set_title("Answers that say a number")
    b.text(0.5, -0.24, "grey: scrambled, every answer wrong; blue: digits; green: digits and words\n"
           "black: the recipe at 20, 30 and 40 epochs, against text alone at the same",
           transform=b.transAxes, ha="center", fontsize=8, color=INK2)
    fig.suptitle("Skills over text at 8.9M parameters, 3 seeds (dots)", fontsize=10, color=INK2, y=1.01)
    save(fig, "cost_and_transfer")


def main() -> None:
    R = load()
    (HERE / "results.md").write_text("\n".join(tables(R, catalogue_alone())), encoding="utf-8", newline="\n")
    figure(R)
    print(f"{sum(len(v) for v in R.values())} runs: results.md and figures/ written")


if __name__ == "__main__":
    main()
