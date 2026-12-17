"""Tables and charts from results/<tag>/*.json.

    python -m experiments.skill_unlock.analyze            # all tags -> results/summary.md, img/*.svg

Steps-to-threshold counts every training step of the run, prerequisite
phases included (the compute view); `target-phase` counts only the
steps after the prerequisite phase (the transfer view). A run that
never reaches the threshold is reported as not reached, with its best
accuracy. Curves average seeds; a run stopped by its gate keeps its
last value for the rest of the axis.
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES, IMG = HERE / "results", HERE / "img"
PRE = ("drills", "glue", "scrambled")
# chart order = colour slot: a colour follows its arm in every chart
DIRECT_ARMS = ("direct", "drills_direct", "internalize", "mix_direct", "internalize+drills")
TRACE_ARMS = ("trace", "drills_trace", "scrambled_trace", "glue_trace")
LADDER = {
    "ref": "ref: fine trace, LSB, fresh data",
    "pool20k": "fixed pool of 20,480",
    "pool2k": "fixed pool of 2,048",
    "pool1k": "fixed pool of 1,024",
    "pool512": "fixed pool of 512",
    "pool192": "fixed pool of 192 (earlier screen)",
    "msb": "MSB digit order",
    "coarse": "coarse scratchpad",
    "coarse_msb": "coarse + MSB (earlier format)",
    "noise": "templates in 4 languages",
    "noise_rope": "templates + RoPE",
    "rope": "RoPE",
    "b64": "batch 64",
    "direct": "direct answer",
    "direct_msb": "direct answer, MSB",
    "old": "all earlier choices together",
}
# fixed categorical order (dataviz reference palette, light mode)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def load(tag: str) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = {}
    for p in sorted((RES / tag).glob("*.json")):
        name = p.stem.rsplit("_s", 1)[0]
        runs.setdefault(name, []).append(json.loads(p.read_text(encoding="utf-8")))
    return runs


def target_of(arm: str, run: dict) -> str:
    if arm in DIRECT_ARMS or run["arm"] == "direct":
        return "direct"
    return "trace"


def first(run: dict, task: str, level: float):
    for row in run["curve"]:
        if row.get(task, 0) >= level:
            return row["step"]
    return None


def pre_steps(run: dict) -> int:
    return sum(p["steps"] for p in run["phases"] if p["phase"] in PRE)


def fmt(xs: list) -> str:
    got = [x for x in xs if x is not None]
    if not got:
        return "not reached"
    s = f"{st.mean(got):.0f}" + (f" ± {st.stdev(got):.0f}" if len(got) > 1 else "")
    return s + ("" if len(got) == len(xs) else f" ({len(got)}/{len(xs)} reached)")


def table(tag: str, runs: dict[str, list[dict]]) -> list[str]:
    out = ["| arm | target | seeds | steps to 50% | steps to 90% | prerequisite steps "
           "| target-phase steps to 90% | best accuracy (mean) | per seed |",
           "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    order = [a for a in (*DIRECT_ARMS, *TRACE_ARMS) if a in runs] + [a for a in runs
                                                                    if a not in DIRECT_ARMS + TRACE_ARMS]
    for arm in order:
        rs = runs[arm]
        tgt = target_of(arm, rs[0])
        half = [first(r, tgt, 0.5) for r in rs]
        reach = [first(r, tgt, 0.9) for r in rs]
        pre = [pre_steps(r) for r in rs]
        phase = [None if x is None else x - p for x, p in zip(reach, pre)]
        best = [max(row.get(tgt, 0) for row in r["curve"]) for r in rs]
        seeds = ", ".join(f"{b:.2f}@{r['steps']}" for b, r in zip(best, rs))
        out.append(f"| {arm} | {tgt} | {len(rs)} | {fmt(half)} | {fmt(reach)} "
                   f"| {fmt(pre) if any(pre) else '0'} | {fmt(phase)} | {st.mean(best):.3f} | {seeds} |")
    return out


def mean_curve(rs: list[dict], task: str, xmax: int, every: int) -> list[tuple[int, float]]:
    pts = []
    for x in range(0, xmax + 1, every):
        vals = []
        for r in rs:
            last = 0.0
            for row in r["curve"]:
                if row["step"] <= x:
                    last = row.get(task, last)
            vals.append(last)
        pts.append((x, st.mean(vals)))
    return pts


def svg_lines(series: list[tuple[str, list[tuple[int, float]]]], title: str, xlabel: str,
              ylabel: str, xmax: int) -> str:
    W, H, L, R, Tp, B = 760, 380, 64, 170, 44, 52
    pw, ph = W - L - R, H - Tp - B
    sx = lambda x: L + pw * x / xmax
    sy = lambda y: Tp + ph * (1 - y)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="system-ui, sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="{L}" y="22" font-size="15" font-weight="600" fill="#191919">{title}</text>']
    for k in range(0, 6):
        y = k / 5
        o.append(f'<line x1="{L}" x2="{L + pw}" y1="{sy(y):.1f}" y2="{sy(y):.1f}" stroke="#e6e6e6"/>')
        o.append(f'<text x="{L - 8}" y="{sy(y) + 4:.1f}" text-anchor="end" fill="#666666">{y:.0%}</text>')
    step = 5000 if xmax > 12000 else 1000 if xmax > 4000 else 500
    for x in range(0, xmax + 1, step):
        o.append(f'<text x="{sx(x):.1f}" y="{Tp + ph + 18}" text-anchor="middle" fill="#666666">{x}</text>')
    o.append(f'<line x1="{L}" x2="{L + pw}" y1="{Tp + ph}" y2="{Tp + ph}" stroke="#999999"/>')
    o.append(f'<text x="{L + pw / 2}" y="{H - 10}" text-anchor="middle" fill="#666666">{xlabel}</text>')
    o.append(f'<text x="16" y="{Tp + ph / 2}" transform="rotate(-90 16 {Tp + ph / 2})" '
             f'text-anchor="middle" fill="#666666">{ylabel}</text>')
    ends = []
    for i, (name, pts) in enumerate(series):
        slot = (DIRECT_ARMS.index(name) if name in DIRECT_ARMS else
                TRACE_ARMS.index(name) if name in TRACE_ARMS else i)
        c = COLORS[slot % len(COLORS)]
        d = " ".join(f"{'M' if j == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for j, (x, y) in enumerate(pts))
        o.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round">'
                 f'<title>{name}</title></path>')
        for x, y in pts:
            o.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="6" fill="transparent">'
                     f'<title>{name}: step {x}, {y:.1%}</title></circle>')
        ends.append([sy(pts[-1][1]), name, c])
    ends.sort()
    for j in range(1, len(ends)):                      # keep end labels apart
        ends[j][0] = max(ends[j][0], ends[j - 1][0] + 15)
    for y, name, c in ends:
        o.append(f'<line x1="{L + pw + 4}" x2="{L + pw + 14}" y1="{y:.1f}" y2="{y:.1f}" stroke="{c}" stroke-width="2"/>')
        o.append(f'<text x="{L + pw + 18}" y="{y + 4:.1f}" fill="#191919">{name}</text>')
    o.append("</svg>")
    return "\n".join(o)


def svg_bars(rows: list[tuple[str, float | None, float, str]], title: str, xmax: int) -> str:
    """rows: (label, steps to threshold or None, best accuracy, note)."""
    W, L, R, Tp, rh = 860, 250, 230, 44, 26
    H = Tp + rh * len(rows) + 40
    pw = W - L - R
    sx = lambda x: L + pw * x / xmax
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="system-ui, sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="{L}" y="22" font-size="15" font-weight="600" fill="#191919">{title}</text>']
    for x in range(0, xmax + 1, 1000):
        o.append(f'<line x1="{sx(x):.1f}" x2="{sx(x):.1f}" y1="{Tp - 6}" y2="{Tp + rh * len(rows)}" stroke="#e6e6e6"/>')
        o.append(f'<text x="{sx(x):.1f}" y="{Tp + rh * len(rows) + 16}" text-anchor="middle" fill="#666666">{x}</text>')
    o.append(f'<text x="{L + pw / 2}" y="{H - 6}" text-anchor="middle" fill="#666666">'
             f'training steps to 90% held-out exact (mean of seeds)</text>')
    for i, (label, steps, best, note) in enumerate(rows):
        y = Tp + i * rh
        o.append(f'<text x="{L - 8}" y="{y + 15}" text-anchor="end" fill="#191919">{label}</text>')
        if steps is None:
            o.append(f'<rect x="{L}" y="{y + 5}" width="{pw}" height="14" fill="none" stroke="#999999" '
                     f'stroke-dasharray="4 3" rx="4"><title>{label}: not reached; best {best:.1%}</title></rect>')
            o.append(f'<text x="{L + pw + 8}" y="{y + 16}" fill="#191919">not reached, best {best:.0%}</text>')
        else:
            o.append(f'<rect x="{L}" y="{y + 5}" width="{max(2.0, sx(steps) - L):.1f}" height="14" fill="#257de0" rx="4">'
                     f'<title>{label}: {steps:.0f} steps</title></rect>')
            o.append(f'<text x="{sx(steps) + 6:.1f}" y="{y + 16}" fill="#191919">{steps:.0f}{note}</text>')
    o.append("</svg>")
    return "\n".join(o)


def main() -> None:
    IMG.mkdir(exist_ok=True)
    md = ["# Results (generated by analyze.py)", ""]
    mul = load("mul3x3")
    if mul:
        md += ["## 3x3 multiplication: arms", ""] + table("mul3x3", mul) + [""]
        budget = max(r["config"]["budget"] for rs in mul.values() for r in rs)
        series = [(arm, mean_curve(mul[arm], "direct", budget, 250)) for arm in DIRECT_ARMS
                  if arm in mul]
        (IMG / "direct_curves.svg").write_text(svg_lines(
            series, "3x3 multiplication, direct answer: held-out exact match",
            "training steps (all phases)", "exact match", budget), encoding="utf-8")
        series = [(arm, mean_curve(mul[arm], "trace", 3000, 250)) for arm in TRACE_ARMS
                  if arm in mul]
        (IMG / "trace_curves.svg").write_text(svg_lines(
            series, "3x3 multiplication with its trace: held-out exact match",
            "training steps (all phases)", "exact match", 3000), encoding="utf-8")
    long = load("mul3x3_long")
    if long:
        md += ["## 3x3 multiplication, direct answer: 20,000-step budget", ""] + table("mul3x3_long", long) + [""]
        budget = max(r["config"]["budget"] for rs in long.values() for r in rs)
        series = [(arm, mean_curve(long[arm], "direct", budget, 500)) for arm in DIRECT_ARMS
                  if arm in long]
        (IMG / "direct_long.svg").write_text(svg_lines(
            series, "3x3 multiplication, direct answer, 20k steps: held-out exact match",
            "training steps (all phases)", "exact match", budget), encoding="utf-8")
    lad = load("ladder")
    if lad:
        md += ["## Diagnosis ladder (one factor changed from `ref`)", ""] + table("ladder", lad) + [""]
        rows = []
        for rung in [k for k in LADDER if k in lad]:
            rs = lad[rung]
            tgt = target_of(rung, rs[0])
            reach = [first(r, tgt, 0.9) for r in rs]
            best = st.mean(max(row.get(tgt, 0) for row in r["curve"]) for r in rs)
            got = [x for x in reach if x is not None]
            note = "" if len(got) == len(reach) else f" ({len(got)}/{len(reach)} seeds)"
            rows.append((LADDER[rung], st.mean(got) if got else None, best, note))
        budget = max(r["config"]["budget"] for rs in lad.values() for r in rs)
        (IMG / "ladder.svg").write_text(svg_bars(
            rows, "What each factor costs: 3x3 multiplication, 0.8M-parameter model", budget),
            encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
