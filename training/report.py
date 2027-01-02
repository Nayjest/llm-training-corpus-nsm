"""Figures and tables of every finished run, drawn from the committed files.

    python -m training.report

Per run, `runs/<run>/figures/`: its training loss, and bits per
character and answers right per language, epoch by epoch; for a run
with the skill stream, `skills`: how many skills pass 90% by step, and
each skill's share right at the end. For the paper,
`paper/figures/` and `paper/tables/`: the configurations side by side on
the paper's datasets version, PAPER_VERSION (mean over seeds, the band
from the lowest to the highest seed), against
the baselines; the success criteria of the pre-registration, judged; and
paired tests between configurations. And the table of runs in
training/README.md. Drawing the same files again gives the same bytes.
"""

from __future__ import annotations

import gzip
import json
import math
import statistics
from collections import defaultdict
from functools import cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from training import data  # noqa: E402
from training.common import HERE, PAPER, RUNS, read_json, read_jsonl, records  # noqa: E402

LANGS = ("en", "es", "pl", "uk")
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]     # categorical slots 1-4, validated
BASELINE = "#8a8a8a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FIGURES, TABLES = PAPER / "figures", PAPER / "tables"
MARK = ("<!-- runs:start -->", "<!-- runs:end -->")

plt.rcParams.update({
    "svg.hashsalt": "nsm", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2, "figure.dpi": 100})


def save(fig, folder, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    fig.savefig(folder / f"{name}.png", bbox_inches="tight", dpi=160, metadata={"Software": None})
    plt.close(fig)


# ---------------------------------------------------------------- loading

def runs() -> list[dict]:
    """Every finished run, with its metrics and final evaluation."""
    found = []
    for path in sorted(RUNS.glob("*/run.json")):
        info = read_json(path)
        if info.get("status") != "done" or info.get("smoke"):
            continue
        folder = path.parent
        version = info["dataset"]["version"]
        rows = read_jsonl(folder / "metrics.jsonl")
        info["evals"] = [r for r in rows if r["kind"] == "eval"]
        info["train_rows"] = [r for r in rows if r["kind"] == "train"]
        info["summary"] = read_json(folder / "eval" / f"d{version}" / "summary.json")
        info["folder"] = folder
        found.append(info)
    return found


@cache
def kinds(lang: str, split: str, version: str) -> list[str]:
    """The type of each record of a split, by its place in the file."""
    found = data.types(lang, version)
    return [found.get(text.strip(data.NL), "") for text in records(lang, split, version)]


def answers(folder) -> dict[tuple, dict]:
    """A run's answers, in `folder` eval/d<version>, each with that version.
    Runs before data.types left line breaks out of the texts have no type
    for a few records; it is looked up again here."""
    version = folder.name.removeprefix("d")
    with gzip.open(folder / "answers.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = {(r["lang"], r["split"], r["record"], r["line"]): r for r in map(json.loads, f)}
    for (lang, split, record, _), r in rows.items():
        r["version"] = version
        if not r["type"]:
            r["type"] = kinds(lang, split, version)[record]
    return rows


def baselines(version: str) -> dict | None:
    path = RUNS / "baselines" / f"d{version}" / "summary.json"
    return read_json(path) if path.exists() else None


def groups(found: list[dict]) -> dict[str, list[dict]]:
    """Runs by configuration and dataset version, seeds in order."""
    by = defaultdict(list)
    for r in found:
        by[f"{r['config']['name']} d{r['dataset']['version']}"].append(r)
    return {k: sorted(v, key=lambda r: r["seed"]) for k, v in sorted(by.items(), key=lambda kv: (
        kv[1][0]["parameters"]["total"], kv[0]))}


def spread(values: list[float]) -> tuple[float, float, float, float]:
    """Mean, standard deviation (0 for one seed), lowest, highest."""
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return statistics.mean(values), sd, min(values), max(values)


def fmt(values: list[float], digits: int = 3, pct: bool = False) -> str:
    if not values:
        return "—"
    mean, sd, _, _ = spread(values)
    scale = 100 if pct else 1
    d = 1 if pct else digits
    return f"{mean * scale:.{d}f}" + (f" ± {sd * scale:.{d}f}" if len(values) > 1 else "")


# ---------------------------------------------------------------- figures of one run

def run_figures(r: dict) -> None:
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3.4))
    rows = r["train_rows"]
    a.plot([x["tokens"] / 1e6 for x in rows], [x["loss"] for x in rows], color=SERIES[0], linewidth=1.2)
    a.set(title="Training loss", xlabel="tokens seen (M)", ylabel="nats per token")
    a.set_yscale("log")
    for ax, key, title, ylabel in ((b, "bpc", "valid: bits per character", "bits per character (log)"),
                                   (c, "accuracy", "valid: answers given exactly", "share of answers")):
        for i, lang in enumerate(LANGS):
            xs = [e["epoch"] for e in r["evals"]]
            ys = [e[f"valid/{lang}"][key] for e in r["evals"]]
            ax.plot(xs, ys, color=SERIES[i], marker="o", markersize=3.5, label=lang)
        ax.set(title=title, xlabel="epoch", ylabel=ylabel)
        ax.legend(loc="center right", ncols=1)
    b.set_yscale("log")             # epoch 0 (the random model) is 30 times the rest
    c.set_ylim(0, 1)
    fig.suptitle(r["id"], color=INK2, fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, r["folder"] / "figures", "curves")


def skills_figure(r: dict) -> None:
    """A run with the skill stream: how many skills pass the threshold at
    each evaluation, and the final model's share of each skill's held-out
    records exactly right (`evaluate.skills`)."""
    found = r["summary"].get("skills")
    if not found:
        return
    evals = [e for e in r["evals"] if e.get("skills")]
    kinds = sorted(found["kinds"], key=lambda k: (-(found["kinds"][k]["accuracy"] or 0), k))
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, max(3.4, 0.2 * len(kinds) + 1.2)),
                               gridspec_kw={"width_ratios": [1, 1.25]})
    a.plot([e["step"] for e in evals], [e["skills"]["passed"] for e in evals], color=SERIES[0],
           marker="o", markersize=3.5)
    a.axhline(found["total"], color=BASELINE, linewidth=1, linestyle="--")
    a.text(0, found["total"], f" all {found['total']} skills", va="bottom", fontsize=7.5, color=INK2)
    a.set(title=f"skills at {found['threshold']:.0%} of held-out records exactly right",
          xlabel="step", ylabel="skills", ylim=(0, found["total"] * 1.1))
    b.barh(range(len(kinds)), [found["kinds"][k]["accuracy"] or 0 for k in kinds], height=0.6, color=SERIES[0])
    b.axvline(found["threshold"], color=INK2, linewidth=1, linestyle="--")
    b.set_yticks(range(len(kinds)), [k + (" (fact)" if found["kinds"][k]["fact"] else "") for k in kinds],
                 fontsize=7.5)
    b.invert_yaxis()
    b.text(found["threshold"], -0.7, f" {found['threshold']:.0%}", va="bottom", fontsize=7.5, color=INK2)
    b.grid(axis="y", visible=False)
    b.set(xlim=(0, 1), xlabel="share of held-out records exactly right",
          title=f"final model: {found['passed']} of {found['total']} skills pass")
    fig.suptitle(r["id"], color=INK2, fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, r["folder"] / "figures", "skills")


# ---------------------------------------------------------------- figures of the paper

def band(ax, xs, series: list[list[float]], color: str, label: str) -> None:
    """The mean over seeds, and the band from the lowest to the highest."""
    mean = [statistics.mean(v) for v in zip(*series)]
    ax.plot(xs, mean, color=color, label=label, marker="o", markersize=3.5)
    if len(series) > 1:
        ax.fill_between(xs, [min(v) for v in zip(*series)], [max(v) for v in zip(*series)],
                        color=color, alpha=0.18, linewidth=0)


def learning_curves(gs: dict, base: dict | None) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for i, (name, rs) in enumerate(gs.items()):
        n = min(len(r["evals"]) for r in rs)
        xs = [e["tokens"] / 1e6 for e in rs[0]["evals"][:n]]
        for ax, split, key in ((axes[0], "valid", "bpc"), (axes[1], "valid", "accuracy"),
                               (axes[2], "probe", "accuracy")):
            band(ax, xs, [[e[f"{split}/mean"][key] for e in r["evals"][:n]] for r in rs],
                 SERIES[i], label_of(name, rs))
    if base:
        axes[0].axhline(base["results"]["valid/mean"]["gzip_bpc"] / 2, color=BASELINE, linestyle="--",
                        linewidth=1.2, label="half of gzip (criterion 1)")
        for ax, split in ((axes[1], "valid"), (axes[2], "probe")):
            ax.axhline(base["results"][f"{split}/mean"]["accuracy"], color=BASELINE, linestyle="--",
                       linewidth=1.2, label="majority answer")
        axes[1].axhline(0.8, color=INK2, linestyle=":", linewidth=1.2, label="80% (criterion 3)")
    axes[0].set(title="valid: bits per character", xlabel="tokens seen (M)", ylabel="bits per character (log)",
                yscale="log")
    axes[1].set(title="valid: answers given exactly", xlabel="tokens seen (M)", ylabel="share of answers",
                ylim=(0, 1))
    axes[2].set(title="probe: answers given exactly", xlabel="tokens seen (M)", ylabel="share of answers",
                ylim=(0, 1))
    for ax in axes:
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    save(fig, FIGURES, "learning_curves")


def label_of(name: str, rs: list[dict]) -> str:
    return f"{name.split()[0]} ({rs[0]['parameters']['total'] / 1e6:.1f}M, {len(rs)} seed{'s' * (len(rs) > 1)})"


def bars(ax, groups_: list[str], series: list[tuple[str, str, list[list[float]]]], horizontal=False) -> None:
    """Grouped bars: per group, one bar per series (its mean over seeds, a
    line from the lowest to the highest seed)."""
    width = 0.8 / len(series)
    for k, (label, color, values) in enumerate(series):
        pos = [g + (k - (len(series) - 1) / 2) * width for g in range(len(groups_))]
        means = [statistics.mean(v) if v else math.nan for v in values]
        lo = [m - min(v) if v else 0 for m, v in zip(means, values)]
        hi = [max(v) - m if v else 0 for m, v in zip(means, values)]
        if horizontal:
            ax.barh(pos, means, height=width * 0.9, color=color, label=label, xerr=[lo, hi],
                    error_kw={"ecolor": INK2, "elinewidth": 1})
        else:
            ax.bar(pos, means, width=width * 0.9, color=color, label=label, yerr=[lo, hi],
                   error_kw={"ecolor": INK2, "elinewidth": 1})
    if horizontal:
        ax.set_yticks(range(len(groups_)), groups_)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        for g in range(len(groups_)):          # a row of zeros draws nothing: say so
            if all(v and max(v) == 0 for _, _, values in series for v in [values[g]]):
                ax.text(0.01, g, "0 for every one", va="center", fontsize=7.5, color=INK2)
    else:
        ax.set_xticks(range(len(groups_)), groups_)
        ax.grid(axis="x", visible=False)


def final(r: dict, split: str, lang: str, key: str) -> float:
    return r["summary"]["results"][f"{split}/{lang}"][key]


def languages_figure(gs: dict, base: dict | None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for ax, split in zip(axes, ("valid", "probe")):
        series = []
        if base:
            series.append(("majority answer", BASELINE,
                           [[base["results"][f"{split}/{lang}"]["accuracy"]] for lang in LANGS]))
        for i, (name, rs) in enumerate(gs.items()):
            series.append((label_of(name, rs), SERIES[i], [[final(r, split, lang, "accuracy") for r in rs]
                                                            for lang in LANGS]))
        bars(ax, list(LANGS), series)
        ax.set(title=f"{split}: answers given exactly, final model", ylabel="share of answers", ylim=(0, 1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=len(labels), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, FIGURES, "languages")


def family_of(kind: str, packs: dict[str, str], kinds: set[str]) -> str:
    if kind in kinds:
        return kind
    if kind in ("define", "defrule", "name", "newword"):
        return "dictionary (uk)"
    return f"story: {packs.get(kind, '?')}"


def families(rows: dict, packs, kinds) -> dict[tuple[str, str], list[bool]]:
    found = defaultdict(list)
    for (lang, split, _, _), r in rows.items():
        found[(split, family_of(r["type"], packs, kinds))].append(r["right"])
    return found


def types_figure(gs: dict, base_rows: dict | None) -> list[str]:
    """Answers right per family of record types (each record kind, and the
    stories by pack), valid, final model; the families in table form too."""
    from nsm.core.kinds import RECORDS
    from nsm.core.story import Library
    packs = {name: s.pack for name, s in Library.load().scenarios.items()}
    kinds = set(RECORDS)
    per = {}
    for name, rs in gs.items():
        per[name] = [families(answers(r["folder"] / "eval" / f"d{r['dataset']['version']}"), packs, kinds)
                     for r in rs]
    base = families(base_rows, packs, kinds) if base_rows else None
    names = sorted({f for fams in per.values() for f_ in fams for (s, f) in f_ if s == "valid"})
    last = list(gs)[-1]
    order = sorted(names, key=lambda f: -statistics.mean(
        sum(fam[("valid", f)]) / len(fam[("valid", f)]) for fam in per[last]))
    fig, ax = plt.subplots(figsize=(7.5, 0.19 * len(order) + 1.2))
    series = []
    if base:
        series.append(("majority answer", BASELINE,
                       [[sum(base[("valid", f)]) / len(base[("valid", f)])] if base.get(("valid", f)) else []
                        for f in order]))
    for i, (name, rs) in enumerate(gs.items()):
        series.append((label_of(name, rs), SERIES[i],
                       [[sum(fam[("valid", f)]) / len(fam[("valid", f)]) for fam in per[name]] for f in order]))
    size = {f: len(per[last][0][("valid", f)]) for f in order}
    bars(ax, [f"{f} ({size[f]})" for f in order], series, horizontal=True)
    ax.set(title="valid: answers given exactly, by record family (answers in brackets)",
           xlabel="share of answers", xlim=(0, 1))
    ax.tick_params(axis="y", labelsize=7.5)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, FIGURES, "families")
    lines = ["| family | answers (valid, per seed) | " + " | ".join(
        ["majority"] * bool(base) + [n.split()[0] for n in gs]) + " | probe: " + " | ".join(
        n.split()[0] for n in gs) + " |",
        "|---|---:|" + "---:|" * (bool(base) + 2 * len(gs))]
    for f in order:
        n = len(per[last][0][("valid", f)])
        cells = []
        if base:
            v = base.get(("valid", f))
            cells.append(f"{100 * sum(v) / len(v):.0f}%" if v else "—")
        for name in gs:
            cells.append(fmt([sum(fam[("valid", f)]) / len(fam[("valid", f)]) for fam in per[name]], pct=True) + "%")
        for name in gs:
            probe = [sum(fam[("probe", f)]) / len(fam[("probe", f)]) for fam in per[name] if fam.get(("probe", f))]
            cells.append(fmt(probe, pct=True) + "%" if probe else "—")
        lines.append(f"| {f} | {n} | " + " | ".join(cells) + " |")
    return lines


GROUPS = ("scene", "colour", "name: other answers", "name: the answer is the name", "arithmetic",
          "word: other answers", "word: its meaning")
# What probe asks that train never shows: a held-out name, written out (the
# record holds it, but a model must copy it); the meaning of a held-out
# word, or that word for its meaning (no record holds it).
UNSEEN = ("name: the answer is the name", "word: its meaning")


@cache
def probe_groups(version: str) -> dict[tuple[str, int], str]:
    """What each probe record of a version holds out, found in its text by release.py's
    own patterns (records.yaml keeps no tags), in this order: a held-out
    name, a held card's word (or its definition), a held colour, a held
    scenario's thing; what is left are the held sums."""
    from nsm.core.realize import Language
    from nsm.release import WORD, Held
    found = {}
    for lang in LANGS:
        held = Held.of(Language.load(lang))
        # held out as these datasets hold it out: a name train shows is
        # none, though the code now holds it out (John, of 0.1.0's 50)
        shown = {w for text in records(lang, "train", version) for w in WORD.findall(text.lower())}
        names = held.names - shown

        def named(text: str, names=names) -> bool:
            return not names.isdisjoint(WORD.findall(text.lower()))
        kind = kinds(lang, "probe", version)
        for i, text in enumerate(records(lang, "probe", version)):
            if named(text):
                g = "name"
            elif held.words and held.words.search(text) or kind[i] in ("define", "meaning", "words"):
                g = "word"
            elif any(p.search(text) for p in held.traits.values()):
                g = "colour"
            elif any(p.search(text) for p in held.scenes.values()) and kind[i] not in ("arithmetic", "numbers"):
                g = "scene"
            else:
                g = "arithmetic"
            found[(lang, i)] = (g, named)
    return found


def probe_group(r: dict) -> str:
    g, names = probe_groups(r["version"])[(r["lang"], r["record"])]
    if g == "name":
        return "name: the answer is the name" if names(r["gold"]) else "name: other answers"
    if g == "word":
        return "word: its meaning" if r["type"] == "meaning" else "word: other answers"
    return g


def probe_rates(rows: dict) -> dict[str, list[bool]]:
    found = defaultdict(list)
    for r in rows.values():
        if r["split"] == "probe":
            found[probe_group(r)].append(r["right"])
    return found


def probe_figure(gs: dict, base_rows: dict | None) -> list[str]:
    """Answers right on probe, by what the record holds out (H3)."""
    per = {name: [probe_rates(answers(r["folder"] / "eval" / f"d{r['dataset']['version']}")) for r in rs]
           for name, rs in gs.items()}
    base = probe_rates(base_rows) if base_rows else None
    size = {g: len(next(iter(per.values()))[0][g]) for g in GROUPS}
    series = []
    if base:
        series.append(("majority answer", BASELINE, [[sum(base[g]) / len(base[g])] for g in GROUPS]))
    for i, (name, rs) in enumerate(gs.items()):
        series.append((label_of(name, rs), SERIES[i], [[sum(p[g]) / len(p[g]) for p in per[name]] for g in GROUPS]))
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    bars(ax, [f"{g} ({size[g]})" for g in GROUPS], series, horizontal=True)
    ax.set(title="probe: answers given exactly, by what is held out (answers in brackets)",
           xlabel="share of answers", xlim=(0, 1))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=len(series), fontsize=8)
    fig.tight_layout()
    save(fig, FIGURES, "probe")
    lines = ["| held out | answers (four languages) | " + " | ".join(["majority"] * bool(base) + [n.split()[0] for n in gs])
             + " |", "|---|---:|" + "---:|" * (bool(base) + len(gs))]
    for g in GROUPS:
        cells = ([f"{100 * sum(base[g]) / len(base[g]):.1f}%"] if base else []) + [
            fmt([sum(p[g]) / len(p[g]) for p in per[name]], pct=True) + "%" for name in gs]
        lines.append(f"| {g} | {size[g]} | " + " | ".join(cells) + " |")
    seen = {name: [seen_rate(answers(r["folder"] / "eval" / f"d{r['dataset']['version']}")) for r in rs]
            for name, rs in gs.items()}
    cells = ([f"{100 * seen_rate(base_rows):.1f}%"] if base else []) + [
        fmt(seen[name], pct=True) + "%" for name in gs]
    lines.append(f"| **all but {' and '.join(UNSEEN)}** (mean over languages) | "
                 f"{sum(size.values()) - sum(size[g] for g in UNSEEN)} | " + " | ".join(cells) + " |")
    return lines


def seen_rate(rows: dict) -> float:
    """Answers right on probe, mean over the languages, leaving out the
    answers that need what train never shows (UNSEEN)."""
    rates = []
    for lang in LANGS:
        rs = [r["right"] for r in rows.values()
              if r["split"] == "probe" and r["lang"] == lang and probe_group(r) not in UNSEEN]
        rates.append(sum(rs) / len(rs))
    return sum(rates) / len(rates)


def swap_table(gs: dict) -> list[str]:
    """The probe records with a held-out name, as they are and with the
    name swapped for one train shows (`training.swap_names`)."""
    found = {name: [read_json(p) for r in rs
                    if (p := r["folder"] / "eval" / f"d{r['dataset']['version']}" / "swap_names.json").exists()]
             for name, rs in gs.items()}
    if not any(found.values()):
        return []
    langs = next(v for v in found.values() if v)[0]["langs"]

    def rate(result: dict, how: str, part: str) -> float:
        cells = [result["answers"][f"{lang}/{how}/{part}"] for lang in langs]
        return sum(c["right"] for c in cells) / sum(c["total"] for c in cells)

    first = next(v for v in found.values() if v)[0]["answers"]
    lines = ["| answers | n | " + " | ".join(f"{n.split()[0]}: {how}" for n in gs for how in ("held", "swapped"))
             + " |", "|---|---:|" + "---:|" * (2 * len(gs))]
    for part, label in (("name", "the answer is the name"), ("other", "other answers")):
        n = sum(first[f"{lang}/held/{part}"]["total"] for lang in langs)
        cells = [fmt([rate(x, how, part) for x in found[name]], pct=True) + "%" if found[name] else "—"
                 for name in gs for how in ("held", "swapped")]
        lines.append(f"| {label} | {n} | " + " | ".join(cells) + " |")
    return lines


# ---------------------------------------------------------------- the size ladder (paper 5.7)

# S made smaller step by step. These runs have a figure and a table of
# their own, and the other figures and tables of the paper leave them out.
# The datasets version the paper's figures and tables compare runs on: a
# run on another version gets its own figures and its row in README.md,
# and the paper gives it a section of its own.
PAPER_VERSION = "0.1.0"
SMALLER = ("qwen3-4xs", "qwen3-3xs", "qwen3-2xs", "qwen3-xs")
LADDER = SMALLER + ("qwen3-s", "qwen3-m")
REFERENCE, MARGIN = "qwen3-s", 0.05   # a size passes within 5 points of S's mean on both measures


def main_groups(gs: dict) -> dict:
    return {k: v for k, v in gs.items() if k.split()[0] not in SMALLER}


def measures(r: dict) -> tuple[float, float]:
    """Valid answers given exactly, and probe answers without what train
    never shows (UNSEEN); both means over the languages."""
    folder = r["folder"] / "eval" / f"d{r['dataset']['version']}"
    return r["summary"]["results"]["valid/mean"]["accuracy"], seen_rate(answers(folder))


def ladder(gs: dict) -> tuple[dict, dict, tuple[float, float]] | None:
    """The ladder's runs, their measures, and the two pass lines."""
    found = {k: v for k, v in gs.items() if k.split()[0] in LADDER}
    ref = next((k for k in found if k.split()[0] == REFERENCE), None)
    if not ref or len(found) < 2:
        return None
    values = {k: [measures(r) for r in rs] for k, rs in found.items()}
    limits = tuple(statistics.mean(m[i] for m in values[ref]) - MARGIN for i in (0, 1))
    return found, values, limits


def sizes_figure(gs: dict) -> None:
    got = ladder(gs)
    if not got:
        return
    found, values, limits = got
    names = list(found)
    xs = [found[n][0]["parameters"]["total"] / 1e6 for n in names]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    for i, label in enumerate(("valid", "probe, without what train never shows")):
        ys = [[m[i] for m in values[n]] for n in names]
        means = [statistics.mean(v) for v in ys]
        a.errorbar(xs, means, yerr=[[m - min(v) for m, v in zip(means, ys)], [max(v) - m for m, v in zip(means, ys)]],
                   color=SERIES[i], marker="o", markersize=5, elinewidth=1, ecolor=INK2, label=label)
        a.axhline(limits[i], color=SERIES[i], linestyle=":", linewidth=1.4,
                  label=f"{label.split(',')[0]}: pass line, S less 5 points ({100 * limits[i]:.1f}%)")
    bpc = [[r["summary"]["results"]["valid/mean"]["bpc"] for r in found[n]] for n in names]
    means = [statistics.mean(v) for v in bpc]
    b.errorbar(xs, means, yerr=[[m - min(v) for m, v in zip(means, bpc)], [max(v) - m for m, v in zip(means, bpc)]],
               color=SERIES[0], marker="o", markersize=5, elinewidth=1, ecolor=INK2)
    ticks = [f"{n.split()[0].removeprefix('qwen3-').upper()}\n{x:.2g}M\n{len(found[n])} seed{'s' * (len(found[n]) > 1)}"
             for n, x in zip(names, xs)]
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xticks(xs, ticks)
        ax.minorticks_off()
        ax.set_xlabel("parameters (log scale)")
    a.margins(y=0.1)
    a.set(title="answers given exactly, by model size", ylabel="share of answers")
    b.set(title="valid: bits per character, by model size", ylabel="bits per character")
    shown = sorted(zip(*a.get_legend_handles_labels()), key=lambda hl: "pass line" in hl[1])
    fig.legend(*zip(*shown), loc="lower center", ncols=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, FIGURES, "sizes")


def sizes_table(gs: dict, base_rows: dict | None, base: dict | None) -> list[str]:
    got = ladder(gs)
    if not got:
        return []
    found, values, limits = got
    lines = ["| model | params | of them, embedding | seeds | train min | valid bpc | valid answers | "
             "probe answers | probe, without what train never shows | bench | passes |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    if base and base_rows:
        res = base["results"]
        lines.append(f"| majority answer | — | — | — | — | — | {100 * res['valid/mean']['accuracy']:.1f}% | "
                     f"{100 * res['probe/mean']['accuracy']:.1f}% | {100 * seen_rate(base_rows):.1f}% | "
                     f"{100 * base.get('bench', {}).get('all', {}).get('rate', math.nan):.1f}% | — |")
    for name, rs in found.items():
        p = rs[0]["parameters"]
        valid, probe = ([m[i] for m in values[name]] for i in (0, 1))
        fails = [what for what, v, limit in (("valid", valid, limits[0]), ("probe", probe, limits[1]))
                 if statistics.mean(v) < limit]
        benches = [r["summary"]["bench"]["all"]["rate"] for r in rs if r["summary"].get("bench")]
        lines.append(
            f"| {name.split()[0]} | {p['total'] / 1e6:.2f}M | {100 * p['embedding'] / p['total']:.0f}% | {len(rs)} | "
            f"{fmt([r['train_seconds'] / 60 for r in rs], 0)} | "
            f"{fmt([r['summary']['results']['valid/mean']['bpc'] for r in rs])} | {fmt(valid, pct=True)}% | "
            f"{fmt([r['summary']['results']['probe/mean']['accuracy'] for r in rs], pct=True)}% | "
            f"{fmt(probe, pct=True)}% | {fmt(benches, pct=True) + '%' if benches else '—'} | "
            + ("yes" if not fails else "**no**: " + ", ".join(fails)) + " |")
    lines.append("")
    lines.append(f"Pass lines: valid at least {100 * limits[0]:.1f}%, probe without what train never shows "
                 f"at least {100 * limits[1]:.1f}% (the mean of S's seeds, less 5 points).")
    return lines + [""] + sizes_families(found)


def sizes_families(found: dict) -> list[str]:
    """Valid answers per record family down the ladder, the families that
    lose most from S to the smaller sizes first."""
    from nsm.core.kinds import RECORDS
    from nsm.core.story import Library
    packs = {name: s.pack for name, s in Library.load().scenarios.items()}
    kinds = set(RECORDS)
    rate = {}
    for name, rs in found.items():
        per = [families(answers(r["folder"] / "eval" / f"d{r['dataset']['version']}"), packs, kinds) for r in rs]
        rate[name] = {f: statistics.mean(sum(p[k]) / len(p[k]) for p in per)
                      for k in per[0] if k[0] == "valid" for f in [k[1]]}
        size = {k[1]: len(v) for k, v in per[0].items() if k[0] == "valid"}
    ref = next(k for k in found if k.split()[0] == REFERENCE)
    smaller = [k for k in found if k.split()[0] in SMALLER]
    order = sorted(rate[ref], key=lambda f: (-statistics.mean(rate[ref][f] - rate[k][f] for k in smaller), f))
    lines = ["## Valid answers by record family",
             "",
             "Mean over seeds; the families that lose most from S to the smaller sizes, on average, come first.",
             "",
             "| family | answers | " + " | ".join(k.split()[0] for k in found) + " |",
             "|---|---:|" + "---:|" * len(found)]
    for f in order:
        lines.append(f"| {f} | {size[f]} | " + " | ".join(f"{100 * rate[k][f]:.0f}%" for k in found) + " |")
    return lines


def bench_figure(gs: dict, base: dict | None) -> None:
    rows = {name: [r["summary"].get("bench") for r in rs] for name, rs in gs.items()}
    if not any(b for bs in rows.values() for b in bs):
        return
    def rate(b, s):
        v = b["by_skill"].get(s)
        return v["passed"] / v["total"] if v else math.nan

    last = [b for b in rows[list(gs)[-1]] if b]
    skills = sorted({s for bs in rows.values() for b in bs if b for s in b["by_skill"]},
                    key=lambda s: (-statistics.mean(rate(b, s) for b in last), s))
    size = {s: next(b["by_skill"][s]["total"] for bs in rows.values() for b in bs if b and s in b["by_skill"])
            for s in skills}
    fig, ax = plt.subplots(figsize=(7.5, 0.24 * len(skills) + 1.2))
    series = []
    if base and base.get("bench"):
        series.append(("majority answer", BASELINE, [[rate(base["bench"], s)] for s in skills]))
    for i, (name, rs) in enumerate(gs.items()):
        series.append((label_of(name, rs), SERIES[i], [[rate(b, s) for b in rows[name] if b] for s in skills]))
    bars(ax, [f"{s} ({size[s]})" for s in skills], series, horizontal=True)
    ax.set(title="bench: questions passed, by skill (all languages; questions in brackets)",
           xlabel="share passed", xlim=(0, 1))
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, FIGURES, "bench")


# ---------------------------------------------------------------- tables

def mcnemar(a: dict, b: dict, split: str) -> tuple[int, int, float]:
    """Answers only `a` gets right, only `b` gets right, and the exact
    two-sided p of McNemar's test (a binomial test on those)."""
    only_a = sum(1 for k, r in a.items() if k[1] == split and r["right"] and not b[k]["right"])
    only_b = sum(1 for k, r in a.items() if k[1] == split and not r["right"] and b[k]["right"])
    n, low = only_a + only_b, min(only_a, only_b)
    if n == 0:
        return only_a, only_b, 1.0
    p = 2 * sum(math.comb(n, i) for i in range(low + 1)) / 2 ** n
    return only_a, only_b, min(1.0, p)


def results_table(gs: dict, base: dict | None) -> list[str]:
    head = ("| model | params | seeds | train min | train bpc | valid bpc | valid bpc text | "
            "valid bpc answers | probe bpc | train answers | valid answers | probe answers | bench |")
    lines = [head, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    if base:
        res = base["results"]
        bench = base.get("bench", {}).get("all", {})
        lines.append(f"| gzip -9 | — | — | — | — | {res['valid/mean']['gzip_bpc']:.3f} | — | — | "
                     f"{res['probe/mean']['gzip_bpc']:.3f} | — | — | — | — |")
        lines.append(f"| majority answer | — | — | — | — | — | — | — | — | — | "
                     f"{100 * res['valid/mean']['accuracy']:.1f}% | {100 * res['probe/mean']['accuracy']:.1f}% | "
                     f"{100 * bench.get('rate', math.nan):.1f}% |")
    for name, rs in gs.items():
        def col(split, key, pct=False):
            return fmt([r["summary"]["results"][f"{split}/mean"][key] for r in rs], pct=pct) + ("%" if pct else "")
        benches = [r["summary"]["bench"]["all"]["rate"] for r in rs if r["summary"].get("bench")]
        lines.append(
            f"| {name.split()[0]} | {rs[0]['parameters']['total'] / 1e6:.1f}M | {len(rs)} | "
            f"{fmt([r['train_seconds'] / 60 for r in rs], 0)} | {col('train', 'bpc')} | {col('valid', 'bpc')} | "
            f"{col('valid', 'bpc_text')} | {col('valid', 'bpc_answers')} | {col('probe', 'bpc')} | "
            f"{col('train', 'accuracy', True)} | {col('valid', 'accuracy', True)} | {col('probe', 'accuracy', True)} | "
            f"{fmt(benches, pct=True) + '%' if benches else '—'} |")
    return lines


def languages_table(gs: dict, base: dict | None) -> list[str]:
    lines = ["| model | split | " + " | ".join(f"{l} bpc | {l} answers" for l in LANGS) + " |",
             "|---|---|" + "---:|" * (2 * len(LANGS))]
    for split in ("train", "valid", "probe"):
        if base and split != "train":
            res = base["results"]
            lines.append(f"| baselines | {split} | " + " | ".join(
                f"{res[f'{split}/{l}']['gzip_bpc']:.3f} (gzip) | {100 * res[f'{split}/{l}']['accuracy']:.1f}%"
                for l in LANGS) + " |")
        for name, rs in gs.items():
            lines.append(f"| {name.split()[0]} | {split} | " + " | ".join(
                f"{fmt([final(r, split, l, 'bpc') for r in rs])} | "
                f"{fmt([final(r, split, l, 'accuracy') for r in rs], pct=True)}%" for l in LANGS) + " |")
    return lines


def criteria_table(gs: dict, base: dict | None) -> list[str]:
    """The four criteria of the pre-registration, per configuration and seed."""
    lines = ["| model | seed | 1. learns (bpc ≤ ½ gzip, ≤ 1.1 × train) | 2. words train shows (≥ 99%) | "
             "3. valid answers (≥ 80%, > majority) | 4. carries over (bench > majority; probe ≥ valid − 10) |",
             "|---|---:|---|---|---|---|"]
    if not base:
        return lines
    res = base["results"]
    ok = {True: "pass", False: "**fail**"}
    for name, rs in gs.items():
        for r in rs:
            s = r["summary"]["results"]
            c1 = all(s[f"valid/{l}"]["bpc"] <= res[f"valid/{l}"]["gzip_bpc"] / 2
                     and s[f"valid/{l}"]["bpc"] <= 1.1 * s[f"train/{l}"]["bpc"] for l in LANGS)
            worst = max(s[f"valid/{l}"]["bpc"] / (res[f"valid/{l}"]["gzip_bpc"] / 2) for l in LANGS)
            gap = max(s[f"valid/{l}"]["bpc"] / s[f"train/{l}"]["bpc"] for l in LANGS)
            vocab = r["summary"]["vocabulary"]
            known = {l: 1 - vocab[l]["unknown"] / vocab[l]["words"] if vocab[l]["words"] else 0 for l in LANGS}
            c2 = all(v >= 0.99 for v in known.values())
            acc = s["valid/mean"]["accuracy"]
            c3 = acc >= 0.8 and all(s[f"valid/{l}"]["accuracy"] > res[f"valid/{l}"]["accuracy"] for l in LANGS)
            bench = r["summary"].get("bench")
            bb = base.get("bench")
            c4b = bench and bb and all(bench["by_lang"][l]["passed"] > bb["by_lang"][l]["passed"] for l in LANGS)
            c4p = s["probe/mean"]["accuracy"] >= acc - 0.10
            lines.append(
                f"| {name.split()[0]} | {r['seed']} | {ok[c1]}: worst {worst:.2f} of ½ gzip, {gap:.2f} × train | "
                f"{ok[c2]}: {min(known.values()) * 100:.1f}% at worst; reading in samples.md | "
                f"{ok[c3]}: {100 * acc:.1f}% | "
                + (f"{ok[bool(c4b and c4p)]}: bench {bench['all']['passed']}/{bench['all']['total']}"
                   if bench else "bench not run")
                + f", probe {100 * s['probe/mean']['accuracy']:.1f}% |")
    return lines


def paired_table(gs: dict) -> list[str]:
    """McNemar's test between each pair of configurations, seed by seed;
    then between the seeds of one configuration, which shows how much of
    a difference the seed alone makes."""
    names = list(gs)
    pairs = []
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            for rx in gs[x]:
                ry = next((r for r in gs[y] if r["seed"] == rx["seed"]), None)
                if ry:
                    pairs.append((x, rx, y, ry))
    for x in names:
        rs = sorted(gs[x], key=lambda r: r["seed"])
        pairs += [(x, rx, x, ry) for i, rx in enumerate(rs) for ry in rs[i + 1:]]
    lines = ["| a | seed | b | seed | split | only a right | only b right | p (exact) |",
             "|---|---:|---|---:|---|---:|---:|---:|"]
    for x, rx, y, ry in pairs:
        a = answers(rx["folder"] / "eval" / f"d{rx['dataset']['version']}")
        b = answers(ry["folder"] / "eval" / f"d{ry['dataset']['version']}")
        for split in ("valid", "probe"):
            only_a, only_b, p = mcnemar(a, b, split)
            lines.append(f"| {x.split()[0]} | {rx['seed']} | {y.split()[0]} | {ry['seed']} | {split} | "
                         f"{only_a} | {only_b} | {p:.2g} |")
    return lines


def samples_page(gs: dict) -> list[str]:
    """The final model's continuation of each prompt, seed 0, side by side."""
    firsts = {name: next((r for r in rs if r["seed"] == 0), rs[0]) for name, rs in gs.items()}
    loaded = {name: read_json(r["folder"] / "samples" / "final.json") for name, r in firsts.items()}
    lines = ["# Samples", "", "The greedy continuation of each prompt by the final model of each configuration, "
             "seed 0 (criterion 2). Generated by `python -m training.report` from "
             "`runs/<run>/samples/final.json`.", ""]
    first = next(iter(loaded.values()))["samples"]
    for k, item in enumerate(first):
        lines += [f"## {item['lang']} · {item['type']} · valid record {item['record']}", "",
                  f"Prompt: {item['prompt']}", ""]
        for name, s in loaded.items():
            text = s["samples"][k]["text"].strip()
            lines += [f"**{name.split()[0]}**", "", "```text", text or "(nothing)", "```", ""]
    return lines


def write_table(name: str, title: str, lines: list[str], note: str = "") -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    body = [f"# {title}", ""] + ([note, ""] if note else []) + lines
    (TABLES / f"{name}.md").write_text("\n".join(body) + "\n", encoding="utf-8", newline="\n")


def answer_table(found: list[dict]) -> list[str]:
    """Split answer quality from termination without relabeling historical runs."""
    rows = []
    for r in found:
        for layout, field in (("corpus", "results"), ("chat", "results_chat")):
            for split in ("valid", "probe"):
                stats = r["summary"].get(field, {}).get(f"{split}/mean", {})
                if "reply_accuracy" not in stats:
                    continue
                values = [stats.get(key) for key in
                          ("accuracy", "reply_accuracy", "content_accuracy", "ending_accuracy")]
                scores = " | ".join("—" if v is None else f"{100 * v:.1f}%" for v in values)
                rows.append(f"| [{r['id']}](runs/{r['id']}/) | {layout} | {split} | {scores} |")
    if not rows:
        return []
    return ["", "### [Answers and endings](#answer-metrics)", "",
            "| run | layout | split | strict | reply | content | ending |",
            "|---|---|---|---:|---:|---:|---:|", *rows]


def readme_runs(found: list[dict]) -> None:
    path = HERE / "README.md"
    text = path.read_text(encoding="utf-8")
    rows = ["| run | params | data | minutes | valid bpc | valid answers | probe answers | bench |",
            "|---|---:|---|---:|---:|---:|---:|---:|"]
    for r in found:
        s = r["summary"]["results"]
        bench = r["summary"].get("bench")
        rows.append(f"| [{r['id']}](runs/{r['id']}/) | {r['parameters']['total'] / 1e6:.1f}M | "
                    f"{r['dataset']['version']} | {r['train_seconds'] / 60:.0f} | {s['valid/mean']['bpc']:.3f} | "
                    f"{100 * s['valid/mean']['accuracy']:.1f}% | {100 * s['probe/mean']['accuracy']:.1f}% | "
                    + (f"{bench['all']['passed']}/{bench['all']['total']}" if bench else "—") + " |")
    rows.extend(answer_table(found))
    cognitive = [(r["id"], r["summary"]["book_cognition_v2"]) for r in found if "book_cognition_v2" in r["summary"]]
    if cognitive:
        rows += ["", "### [Book cognition v2](../bench/books/README.md)", "",
                 "| run | layout | content | format | both orders | changed fact | all four |",
                 "|---|---|---:|---:|---:|---:|---:|"]
        for run, block in cognitive:
            s = block["all"]
            rows.append(f"| [{run}](runs/{run}/) | {block['layout']} | {s['content_ok']}/{s['prompts']} | "
                        f"{s['format_ok']}/{s['prompts']} | {s['both_content']}/{s['questions']} | "
                        f"{s['switched_content']}/{s['pair_orders']} | {s['joint_content']}/{s['pairs']} |")
    transfer = [(r["id"], r["summary"]["transfer"]) for r in found if "transfer" in r["summary"]]
    if transfer:
        rows += ["", "### [Transfer scores](#rule-and-event-transfer)", "",
                 "| run | languages | depots | scoring | accuracy | coverage | both events | both rules | all four |",
                 "|---|---|---:|---|---:|---:|---:|---:|---:|"]
        for run, block in transfer:
            for mode in ("exact", "rank"):
                s = block[mode]["all"]["source"]
                rows.append(f"| [{run}](runs/{run}/) | {', '.join(block['translations'])} | {block['sources']} | "
                            f"{mode} | {s['accuracy']:.2%} | {s['coverage']:.2%} | {s['event_both']:.2%} | "
                            f"{s['law_both']:.2%} | {s['all_four']:.2%} |")
    composition = [(run, block["composition"]) for run, block in transfer if "composition" in block]
    if composition:
        rows += ["", "### [Composition scores](#composition-diagnostics)", "",
                 "Rule, role and application count individual answers. The last four columns show correct applications "
                 "among units that passed both prerequisites. Calibrated scores subtract a per-answer baseline, "
                 "so the application column can differ from raw rank above.", "",
                 "| run | scoring | rule | role | application | items | rule pairs | event pairs | grids |",
                 "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for run, block in composition:
            for mode in ("exact", "calibrated"):
                counts = block[mode]["all"]
                items = counts["items"]
                cells = [f"{items[k]}/{items['total']}" for k in ("rule", "role", "application")]
                for unit in ("items", "law_pairs", "event_pairs", "quartets"):
                    c = counts[unit]
                    cells.append(f"{c['joint']}/{c['both']}" if c["both"] else "— (0 eligible)")
                rows.append(f"| [{run}](runs/{run}/) | {mode} | " + " | ".join(cells) + " |")
    head, rest = text.split(MARK[0], 1)
    _, tail = rest.split(MARK[1], 1)
    path.write_text(f"{head}{MARK[0]}\n" + "\n".join(rows) + f"\n{MARK[1]}{tail}", encoding="utf-8",
                    newline="\n")


def main() -> None:
    found = runs()
    if not found:
        raise SystemExit("no finished runs")
    for r in found:
        run_figures(r)
        skills_figure(r)
    paper = [r for r in found if r["dataset"]["version"] == PAPER_VERSION]
    every = groups(paper)
    gs = main_groups(every)
    version = PAPER_VERSION
    base = baselines(version)
    base_folder = RUNS / "baselines" / f"d{version}"
    base_rows = answers(base_folder) if (base_folder / "answers.jsonl.gz").exists() else None
    sizes_figure(every)
    sizes = sizes_table(every, base_rows, base)
    if sizes:
        write_table("sizes", "How small a model can be", sizes,
                    "S made smaller, trained the same way (paper section 5.7). Final models; mean ± sd over "
                    "seeds. A size passes if both its valid answers and its probe answers without what train "
                    "never shows are at most 5 points below S's mean.")
    learning_curves(gs, base)
    languages_figure(gs, base)
    family_lines = types_figure(gs, base_rows)
    bench_figure(gs, base)
    write_table("probe", "Probe by what is held out", probe_figure(gs, base_rows),
                "Answers given exactly on `probe`, final models, mean ± sd over seeds. The group of a record "
                "is found in its text with the patterns of `nsm/release.py` (records.yaml keeps no tags): a "
                "held-out name first, then a held card's word, a held colour, a held scenario's thing; the rest "
                "are the held sums. A held-out name's answers are split by whether the answer is that name.")
    swap = swap_table(gs)
    if swap:
        write_table("swap_names", "Held-out names swapped for seen ones", swap,
                    "The probe records of English and Spanish that hold a held-out name (Robert, Emma, Pablo, "
                    "Carmen), scored as they are (held) and with that name swapped for one train shows "
                    "(swapped), by `python -m training.swap_names`; answers given exactly, mean ± sd over seeds.")
    write_table("results", "Results", results_table(every, base),
                "Final models; mean ± standard deviation over seeds. Bits per character (bpc) and answers "
                "given exactly are means over the four languages; `train` is every 20th record of train.")
    write_table("languages", "Per language", languages_table(every, base), "Final models; mean ± sd over seeds.")
    write_table("criteria", "Success criteria", criteria_table(every, base),
                "The criteria of the pre-registration (paper section 2), judged per run.")
    write_table("families", "By record family", family_lines,
                "Answers given exactly by the final models, per record kind and per pack of stories; "
                "mean ± sd over seeds.")
    write_table("paired", "Paired tests", paired_table(gs),
                "McNemar's test on the same answers: between configurations with the same seed, then "
                "between the seeds of one configuration.")
    (PAPER / "samples.md").write_text("\n".join(samples_page(gs)) + "\n", encoding="utf-8", newline="\n")
    readme_runs(found)
    print(f"{len(found)} runs; on datasets {PAPER_VERSION}, {len(paper)} runs in {len(gs)} configurations "
          f"→ {FIGURES.relative_to(HERE.parent)}, {TABLES.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
