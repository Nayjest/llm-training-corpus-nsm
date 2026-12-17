"""The foundations-transfer experiment: its figures and tables, from the runs.

    python -m training.foundations.analyze

Reads the finished runs of the five `qwen3-s-sym-*` configs (README.md
here says what each arm reads) and writes `figures/` and `results.md`
next to this file. Every number comes from the runs' committed files:
the per-type sums of each evaluation (`[train] eval_types`), run.json,
and bench.jsonl of the final model (`python -m training.bench <run>`).

"Natural" records are every record that is not `symbolic`. Their bits
per character and answers right are pooled over the four languages and
all their types. Effective data (Hernandez et al. 2021, arXiv
2102.01293): at a step of an arm, the natural tokens the control (no
symbolic record) needed to reach the same natural valid bpc, read off
the control run of the same seed, divided by the natural tokens the arm
had read. Only steps where the learning rate is constant are compared
(after the warm-up, before the decay), since the decay moves every
curve at once.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from training.common import RUNS, read_json, read_jsonl  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"

ARMS = {"none": "no symbolic records (control)", "mixed": "mixed in, as released (0.87%)",
        "first": "the same records first (0.87%)", "x6": "mixed in six times (5.0%)",
        "first-x6": "as many first, until learned (5.0%)"}
SHORT = {"none": "none", "mixed": "mixed 0.87%", "first": "first 0.87%", "x6": "mixed 5.0%",
         "first-x6": "first 5.0%"}
COLOR = {"none": "#8a8a8a", "mixed": "#257de0", "first": "#f47230", "x6": "#00b894", "first-x6": "#f2a600"}
SYMBOLIC = "symbolic"
# the kinds whose skills the symbolic records drill: written in digits and symbols as
# they are (75-100% of their records have digits), and the same skills in words
DIGITS = ("estimate", "grid", "numbers", "program", "sequence")
WORDS = ("arithmetic", "calendar", "clock", "spelling")
NEAR_BENCH = ("calendar", "clock", "count", "program", "sequence")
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

def record_kinds() -> set[str]:
    """The record types made by a kind of record, not by a story pack."""
    from nsm.core.kinds import RECORDS
    return set(RECORDS)


def group_of(kind: str, records: set[str]) -> str:
    if kind == SYMBOLIC:
        return "symbolic"
    if kind in DIGITS:
        return "digits"
    if kind in WORDS:
        return "in words"
    return "other kinds" if kind in records else "stories"


GROUPS = ("natural", "digits", "in words", "other kinds", "stories", "symbolic")


def pooled(types: dict, split: str, keep) -> dict:
    """bpc and answers right of the types of `split` that `keep` accepts."""
    s = [0.0] * 6
    for key, row in types.items():
        sp, kind = key.split("/", 1)
        if sp == split and keep(kind):
            s = [a + b for a, b in zip(s, row)]
    chars = s[2] + s[3]
    return {"bpc": (s[0] + s[1]) / chars if chars else math.nan,
            "bpc_text": s[0] / s[2] if s[2] else math.nan,
            "bpc_answers": s[1] / s[3] if s[3] else math.nan,
            "accuracy": s[5] / s[4] if s[4] else math.nan, "answers": s[4]}


def load() -> dict[str, dict[int, dict]]:
    """arm → seed → the run: its evaluations with each group pooled."""
    records = record_kinds()
    found: dict[str, dict[int, dict]] = defaultdict(dict)
    for arm in ARMS:
        for path in sorted(RUNS.glob(f"*_qwen3-s-sym-{arm}_d*_s*/run.json")):
            info = read_json(path)
            if info.get("status") != "done":
                continue
            evals = []
            for row in read_jsonl(path.parent / "metrics.jsonl"):
                if row["kind"] != "eval" or "types" not in row:
                    continue
                e = {"step": row["step"], "tokens": row["tokens"]}
                for split in ("valid", "probe"):
                    e[(split, "natural")] = pooled(row["types"], split, lambda k: k != SYMBOLIC)
                    for g in GROUPS[1:]:
                        e[(split, g)] = pooled(row["types"], split, lambda k, g=g: group_of(k, records) == g)
                evals.append(e)
            bench = path.parent / "eval" / f"d{info['dataset']['version']}" / "bench.jsonl"
            found[arm][info["seed"]] = {"info": info, "evals": evals, "folder": path.parent,
                                        "bench": read_jsonl(bench) if bench.exists() else None}
    return found


def natural_tokens(arm: str, run: dict, sym_per_epoch: float) -> list[float]:
    """Natural tokens read by each evaluation of a run: all of its tokens
    but the symbolic ones, spread evenly over an epoch when mixed in, read
    before everything else when first."""
    info = run["info"]["dataset"]
    out = []
    for e in run["evals"]:
        t = e["tokens"]
        if "first_tokens" in info:
            out.append(max(0.0, t - info["first_tokens"]))
        else:
            w = (info.get("weights") or {}).get(SYMBOLIC, 1)
            out.append(t * (1 - w * sym_per_epoch / info["train_tokens"]))
    return out


# ---------------------------------------------------------------- effective data

def constant_lr(run: dict) -> tuple[int, int]:
    t = run["info"]["config"]["train"]
    return t["warmup"], int(run["info"]["steps"] * (1 - t["decay"]))


def invert(xs: list[float], ys: list[float], y: float) -> float | None:
    """The x where the falling curve (xs, ys) reaches y: linear between
    log x of its points; None outside it. The curve is made to fall by
    keeping its running minimum."""
    low = []
    for v in ys:
        low.append(min(v, low[-1]) if low else v)
    if y > low[0] or y < low[-1]:
        return None
    for i in range(1, len(xs)):
        if low[i] <= y <= low[i - 1] and low[i] < low[i - 1]:
            f = (low[i - 1] - y) / (low[i - 1] - low[i])
            return math.exp(math.log(xs[i - 1]) + f * (math.log(xs[i]) - math.log(xs[i - 1])))
    return None


def effective(found, sym_per_epoch, split="valid", group="natural"):
    """arm → seed → [(step, natural tokens read, tokens the control needed)]
    over the steps of constant learning rate."""
    out = defaultdict(dict)
    for arm, seeds in found.items():
        for seed, run in seeds.items():
            control = found["none"].get(seed)
            if control is None:
                continue
            lo, hi = constant_lr(run)
            c_keep = [i for i, e in enumerate(control["evals"]) if lo <= e["step"] <= hi]
            c_tok = natural_tokens("none", control, sym_per_epoch)
            cx = [c_tok[i] for i in c_keep]
            cy = [control["evals"][i][(split, group)]["bpc"] for i in c_keep]
            n_tok = natural_tokens(arm, run, sym_per_epoch)
            rows = []
            for i, e in enumerate(run["evals"]):
                if lo <= e["step"] <= hi and n_tok[i] > 0:
                    rows.append((e["step"], n_tok[i], e["tokens"], invert(cx, cy, e[(split, group)]["bpc"])))
            out[arm][seed] = rows
    return out


# ---------------------------------------------------------------- statistics

def mean_ci(values: list[float]) -> tuple[float, float]:
    """The mean and the half-width of its 95% interval (Student's t)."""
    values = [v for v in values if v is not None and not math.isnan(v)]
    if not values:
        return math.nan, math.nan
    m = statistics.mean(values)
    if len(values) < 2:
        return m, math.nan
    t = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57}.get(len(values), 2.0)
    return m, t * statistics.stdev(values) / math.sqrt(len(values))


def fmt(m: float, h: float, digits: int = 1, scale: float = 1.0, sign: bool = True) -> str:
    if math.isnan(m):
        return "—"
    s = f"{m * scale:+.{digits}f}" if sign else f"{m * scale:.{digits}f}"
    return s if math.isnan(h) else f"{s} ± {h * scale:.{digits}f}"


def window_multiplier(rows, lo, hi) -> float | None:
    """The geometric mean of tokens-the-control-needed over natural tokens
    read, at the steps in [lo, hi] where the control's curve reaches."""
    logs = [math.log(c / n) for step, n, _, c in rows if lo <= step <= hi and c]
    return math.exp(statistics.mean(logs)) if logs else None


# ---------------------------------------------------------------- figures

def fig_delta(found, split="valid", group="natural", name="delta_natural"):
    """Natural valid bpc of each arm minus the control's, seed by seed, at the same step."""
    arms = [a for a in ARMS if a != "none" and found.get(a)]
    fig, axes = plt.subplots(1, len(arms), figsize=(3.4 * len(arms), 3.0), sharey=True)
    # an arm that reads its symbolic records first reads no natural text meanwhile: its
    # points up to 1,000 steps after that phase sit far above the rest, so they do not set
    # the axis and run off its top
    in_range = []
    for ax, arm in zip(axes, arms):
        per_seed = []
        for seed, run in sorted(found[arm].items()):
            control = found["none"].get(seed)
            if not control:
                continue
            c = {e["step"]: e[(split, group)]["bpc"] for e in control["evals"]}
            pts = [(e["step"], e[(split, group)]["bpc"] - c[e["step"]]) for e in run["evals"]
                   if e["step"] in c and e["step"] >= 250]
            info = run["info"]
            phase = info["dataset"].get("first_tokens", 0) / info["tokens"] * info["steps"]
            in_range += [1000 * d for step, d in pts if not phase or step >= phase + 1000]
            per_seed.append(dict(pts))
            ax.plot([p[0] for p in pts], [1000 * p[1] for p in pts], color=COLOR[arm], linewidth=0.8, alpha=0.55)
        steps = sorted(set.intersection(*(set(p) for p in per_seed))) if per_seed else []
        ax.plot(steps, [1000 * statistics.mean(p[s] for p in per_seed) for s in steps], color=COLOR[arm],
                linewidth=2, label="mean of seeds")
        ax.axhline(0, color=INK2, linewidth=0.8)
        lo, hi = constant_lr(next(iter(found[arm].values())))
        ax.axvspan(hi, max(steps or [hi]), color=GRID, alpha=0.6, linewidth=0)
        ax.set_title(SHORT[arm])
        ax.set_xlabel("step")
    pad = 0.08 * (max(in_range) - min(in_range))
    axes[0].set_ylim(min(in_range) - pad, max(in_range) + pad)
    axes[0].set_ylabel(f"{split} bpc of natural records\nminus the control's (×1000)")
    axes[0].legend(loc="upper right")
    fig.suptitle("Below zero: the arm predicts natural text better than the control at the same step "
                 "(thin: seeds; grey: decay; a long first phase runs off the top)", fontsize=9, color=INK2, y=1.02)
    save(fig, name)


def fig_effective(eff, found, name="effective_data"):
    """Effective natural data over natural data read, per arm: above 1, the symbolic
    records saved natural data; the dashed line is where a symbolic token would be
    worth exactly one natural token."""
    arms = [a for a in ARMS if a != "none" and eff.get(a)]
    fig, axes = plt.subplots(1, len(arms), figsize=(3.4 * len(arms), 3.0), sharey=True)
    ratios = []
    for ax, arm in zip(axes, arms):
        curves = []
        for seed, rows in sorted(eff[arm].items()):
            pts = [(s, c / n) for s, n, _, c in rows if c]
            ratios += [p[1] for p in pts]
            curves.append(dict(pts))
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLOR[arm], linewidth=0.8, alpha=0.55)
        steps = sorted(set.intersection(*(set(c) for c in curves))) if curves else []
        ax.plot(steps, [statistics.geometric_mean([c[s] for c in curves]) for s in steps], color=COLOR[arm], linewidth=2,
                label="mean of seeds")
        rows = next(iter(eff[arm].values()))
        ax.plot([s for s, *_ in rows], [t / n for _, n, t, _ in rows], color=INK2, linewidth=1, linestyle="--",
                label="worth one natural token each")
        ax.axhline(1, color=INK2, linewidth=0.8)
        ax.set_title(SHORT[arm])
        ax.set_xlabel("step")
    # the ratios set the axis; a break-even far above them (a long first phase) runs off its top
    pad = 0.08 * (max(ratios) - min(ratios))
    axes[0].set_ylim(min(ratios) - pad, max(ratios) + pad)
    axes[0].set_ylabel("natural tokens the control needed\n÷ natural tokens read")
    axes[0].legend(loc="upper right")
    save(fig, name)


def fig_symbolic(found, name="symbolic_learned"):
    """Answers right on symbolic valid records, step by step: what each arm learned of them."""
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    for arm in ARMS:
        if not found.get(arm):
            continue
        runs = list(found[arm].values())
        n = min(len(r["evals"]) for r in runs)
        xs = [e["step"] for e in runs[0]["evals"][:n]]
        ys = [statistics.mean(100 * r["evals"][i][("valid", "symbolic")]["accuracy"] for r in runs) for i in range(n)]
        ax.plot(xs, ys, color=COLOR[arm], label=SHORT[arm])
    ax.set_xlabel("step")
    ax.set_ylabel("symbolic valid answers right, %\n(mean of seeds)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, name)


def fig_groups(found, name="groups_final"):
    """Final answers right per group of record types, each arm minus the control, seed by seed."""
    arms = [a for a in ARMS if a != "none" and found.get(a)]
    groups = ["natural", "digits", "in words", "other kinds", "stories"]
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    width = 0.8 / len(arms)
    for j, arm in enumerate(arms):
        for i, g in enumerate(groups):
            diffs = []
            for seed, run in found[arm].items():
                c = found["none"].get(seed)
                if c:
                    diffs.append(100 * (run["evals"][-1][("valid", g)]["accuracy"] - c["evals"][-1][("valid", g)]["accuracy"]))
            x = i + (j - (len(arms) - 1) / 2) * width
            if diffs:
                ax.bar(x, statistics.mean(diffs), width * 0.9, color=COLOR[arm], label=SHORT[arm] if i == 0 else None)
                ax.scatter([x] * len(diffs), diffs, s=10, color=INK, zorder=3)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylabel("final valid answers right,\npoints over the control")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=len(arms))
    save(fig, name)


# ---------------------------------------------------------------- tables

def tables(found, eff, sym_per_epoch) -> str:
    out = []
    out.append("## The runs\n")
    out.append("| arm | seed | run | steps | tokens | symbolic tokens | minutes |")
    out.append("|---|---:|---|---:|---:|---:|---:|")
    for arm in ARMS:
        for seed, run in sorted(found.get(arm, {}).items()):
            info = run["info"]
            nat = natural_tokens(arm, run, sym_per_epoch)[-1]
            out.append(f"| {SHORT[arm]} | {seed} | [{info['id']}](../runs/{info['id']}/) | {info['steps']:,} | "
                       f"{info['tokens'] / 1e6:.1f}M | {(info['tokens'] - nat) / 1e6:.2f}M | {info['seconds'] / 60:.0f} |")

    lo_hi = constant_lr(next(iter(found["none"].values())))
    windows = [("early", 250, 2000), ("middle", 2000, lo_hi[1]), ("all constant-lr steps", lo_hi[0], lo_hi[1])]
    out.append("\n## Effective natural data (valid)\n")
    out.append("Natural tokens the control needed to reach each arm's natural valid bpc, over the natural "
               "tokens the arm read, as a geometric mean over the steps of a window; per seed, then the "
               "mean and its 95% interval over seeds. 1.00 is no transfer. *Break-even* is the ratio a "
               "symbolic token worth one natural token would give (all tokens read over natural ones). "
               f"Windows: early = steps 250–2,000, middle = 2,000–{lo_hi[1]:,}.\n")
    out.append("| arm | window | seed 0 | seed 1 | seed 2 | mean | break-even | a symbolic token, in natural tokens |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for arm in [a for a in ARMS if a != "none" and found.get(a)]:
        for label, lo, hi in windows:
            per, even = {}, []
            for seed, rows in sorted(eff.get(arm, {}).items()):
                per[seed] = window_multiplier(rows, lo, hi)
                pts = [t / n for s, n, t, c in rows if lo <= s <= hi and c]
                if pts:
                    even.append(statistics.geometric_mean(pts))
            vals = [v for v in per.values() if v]
            m, h = mean_ci([math.log(v) for v in vals])
            mean = "—" if math.isnan(m) else (f"{math.exp(m):.3f}" + ("" if math.isnan(h) else
                                                                      f" ({math.exp(m - h):.3f}–{math.exp(m + h):.3f})"))
            be = statistics.geometric_mean(even) if even else math.nan
            worth = (math.exp(m) - 1) / (be - 1) if even and not math.isnan(m) else math.nan
            cells = [f"{per[s]:.3f}" if per.get(s) else "—" for s in (0, 1, 2)]
            out.append(f"| {SHORT[arm]} | {label} | {' | '.join(cells)} | {mean} | {be:.3f} | {worth:+.2f} |")
    out.append("\nThe break-even is taken over the same steps as the ratio: those where the control's "
               "curve reaches the arm's bpc. The last column is (ratio − 1) / (break-even − 1): 1 is a "
               "symbolic token worth one natural token, 0 worth nothing, below 0 harmful.")

    out.append("\n## By group of natural records, against the control\n")
    out.append("Seed by seed against the control: valid bpc minus the control's at the same step (×1000, "
               f"the mean over steps 2,000–{lo_hi[1]:,}), the final model's valid bpc minus the control's "
               "(×1000), and its valid answers right minus the control's (points). Mean over seeds and its "
               "95% interval. Below zero in bpc, above zero in answers: better than the control. Groups "
               "are compared on plain differences, not effective data: a group's curve can be too flat "
               "in the middle of training to read tokens off it.\n")
    out.append("| arm | group | answers | bpc, middle | bpc, final | answers right, final |")
    out.append("|---|---|---:|---:|---:|---:|")
    for arm in [a for a in ARMS if a != "none" and found.get(a)]:
        for g in ("natural", "digits", "in words", "other kinds", "stories", "symbolic"):
            mid, fin, acc = [], [], []
            for seed, run in found.get(arm, {}).items():
                c = found["none"].get(seed)
                if not c:
                    continue
                cb = {e["step"]: e[("valid", g)]["bpc"] for e in c["evals"]}
                mid.append(statistics.mean(e[("valid", g)]["bpc"] - cb[e["step"]] for e in run["evals"]
                                           if 2000 <= e["step"] <= lo_hi[1] and e["step"] in cb))
                fin.append(run["evals"][-1][("valid", g)]["bpc"] - c["evals"][-1][("valid", g)]["bpc"])
                acc.append(run["evals"][-1][("valid", g)]["accuracy"] - c["evals"][-1][("valid", g)]["accuracy"])
            n = int(next(iter(found[arm].values()))["evals"][-1][("valid", g)]["answers"])
            out.append(f"| {SHORT[arm]} | {g} | {n:,} | {fmt(*mean_ci(mid), digits=2, scale=1000)} | "
                       f"{fmt(*mean_ci(fin), digits=2, scale=1000)} | {fmt(*mean_ci(acc), digits=1, scale=100)} |")

    out.append("\n## At the same step: natural valid bpc minus the control's (×1000)\n")
    out.append("Paired by seed (the same seed starts from the same weights in every arm); "
               "the mean over a window's steps, then the mean and its 95% interval over seeds.\n")
    out.append("| arm | early | middle | final (after the decay) |")
    out.append("|---|---:|---:|---:|")
    for arm in [a for a in ARMS if a != "none" and found.get(a)]:
        cells = []
        for lo, hi in [(250, 2000), (2000, lo_hi[1]), (None, None)]:
            diffs = []
            for seed, run in found.get(arm, {}).items():
                c = found["none"].get(seed)
                if not c:
                    continue
                cb = {e["step"]: e[("valid", "natural")]["bpc"] for e in c["evals"]}
                if lo is None:
                    diffs.append(run["evals"][-1][("valid", "natural")]["bpc"] - c["evals"][-1][("valid", "natural")]["bpc"])
                else:
                    d = [e[("valid", "natural")]["bpc"] - cb[e["step"]] for e in run["evals"]
                         if lo <= e["step"] <= hi and e["step"] in cb]
                    diffs.append(statistics.mean(d))
            cells.append(fmt(*mean_ci(diffs), digits=2, scale=1000))
        out.append(f"| {SHORT[arm]} | {' | '.join(cells)} |")

    out.append("\n## The final models\n")
    out.append("Mean over seeds and the band from the lowest to the highest seed. Natural records pooled "
               "over languages and types; *digits*: " + ", ".join(DIGITS) + "; *in words*: "
               + ", ".join(WORDS) + ".\n")
    cols = [("valid", "natural", "bpc"), ("valid", "natural", "accuracy"), ("probe", "natural", "accuracy"),
            ("valid", "digits", "accuracy"), ("valid", "in words", "accuracy"), ("valid", "other kinds", "accuracy"),
            ("valid", "stories", "accuracy"), ("valid", "symbolic", "accuracy")]
    out.append("| arm | " + " | ".join(f"{s} {g} {'bpc' if k == 'bpc' else 'right'}" for s, g, k in cols) + " |")
    out.append("|---|" + "---:|" * len(cols))
    for arm in ARMS:
        runs = list(found.get(arm, {}).values())
        if not runs:
            continue
        cells = []
        for s, g, k in cols:
            v = [r["evals"][-1][(s, g)][k] for r in runs]
            if k == "bpc":
                cells.append(f"{statistics.mean(v):.4f} ({min(v):.4f}–{max(v):.4f})")
            else:
                cells.append(f"{100 * statistics.mean(v):.1f}% ({100 * min(v):.1f}–{100 * max(v):.1f})")
        out.append(f"| {SHORT[arm]} | " + " | ".join(cells) + " |")

    if all(r["bench"] for seeds in found.values() for r in seeds.values()):
        out.append("\n## Bench\n")
        out.append("Cases passed by the final model (`python -m training.bench <run>`), per seed. "
                   "*Natural*: every skill but `symbolic_*`; *near*: " + ", ".join(NEAR_BENCH) + ".\n")
        out.append("| arm | natural | near | symbolic |")
        out.append("|---|---|---|---|")
        for arm in ARMS:
            cells = defaultdict(list)
            total = {}
            for seed, run in sorted(found.get(arm, {}).items()):
                rows = run["bench"]
                for label, keep in (("natural", lambda s: not s.startswith("symbolic")),
                                    ("near", lambda s: s in NEAR_BENCH),
                                    ("symbolic", lambda s: s.startswith("symbolic"))):
                    sel = [r for r in rows if keep(r["skill"])]
                    cells[label].append(sum(r["passed"] for r in sel))
                    total[label] = len(sel)
            if cells:
                out.append(f"| {SHORT[arm]} | " + " | ".join(
                    f"{' / '.join(map(str, cells[k]))} of {total[k]} (mean {statistics.mean(cells[k]):.1f})"
                    for k in ("natural", "near", "symbolic")) + " |")
    return "\n".join(out) + "\n"


def main() -> None:
    found = load()
    if not found.get("none"):
        raise SystemExit("no finished run of qwen3-s-sym-none")
    tok = {arm: next(iter(found[arm].values()))["info"]["dataset"]["train_tokens"]
           for arm in ("none", "mixed") if found.get(arm)}
    sym_per_epoch = tok["mixed"] - tok["none"]
    eff = effective(found, sym_per_epoch)
    fig_delta(found)
    fig_effective(eff, found)
    fig_symbolic(found)
    fig_groups(found)
    text = ("# Foundations transfer: the numbers\n\nDrawn by `python -m training.foundations.analyze` "
            "from the runs; [README.md](README.md) reads them.\n\n"
            f"Symbolic tokens an epoch: {sym_per_epoch:,} of {tok['mixed']:,} ({100 * sym_per_epoch / tok['mixed']:.2f}%).\n\n"
            + tables(found, eff, sym_per_epoch))
    (HERE / "results.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
