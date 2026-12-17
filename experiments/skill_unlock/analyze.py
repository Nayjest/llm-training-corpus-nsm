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


# --- the boundary map ----------------------------------------------------
BOUNDARY_MODELS = ("L4d64", "L2d128", "L4d128", "L8d128", "L16d128", "L4d256")   # by parameters
BOUNDARY_ROUTES = ("direct", "drills_direct", "internalize", "trace")
ROUTE_LABEL = {"direct": "direct answer", "drills_direct": "drills, then direct",
               "internalize": "trace, then internalised", "trace": "with its trace (thinking)"}
INF = float("inf")


def boundary_cells(tag: str = "boundary") -> dict[tuple[str, int, str], list[dict]]:
    cells: dict[tuple[str, int, str], list[dict]] = {}
    for p in sorted((RES / tag).glob("*.json")):
        model, size, route = p.stem.rsplit("_s", 1)[0].split("_", 2)
        cells.setdefault((model, int(size.split("x")[0]), route), []).append(
            json.loads(p.read_text(encoding="utf-8")))
    return cells


def reach_of(run: dict) -> float:
    """Steps to 90% held-out exact on the route's own target, or INF."""
    x = first(run, "trace" if run["arm"] == "trace" else "direct", 0.9)
    return INF if x is None else x


def best_of(run: dict) -> float:
    task = "trace" if run["arm"] == "trace" else "direct"
    return max(row.get(task, 0) for row in run["curve"])


def summary(rs: list[dict]) -> dict:
    reach = sorted(reach_of(r) for r in rs)
    med = reach[len(reach) // 2] if len(reach) % 2 else (reach[len(reach) // 2 - 1] + reach[len(reach) // 2]) / 2
    got = [x for x in reach if x < INF]
    return {"n": len(rs), "ok": len(got), "median": med, "reached": got,
            "best": max(best_of(r) for r in rs), "params": rs[0]["params"],
            "budget": rs[0]["config"]["budget"]}


def kilo(x: float) -> str:
    return "—" if x == INF else f"{x / 1000:.1f}k" if x >= 1000 else f"{x:.0f}"


def cell_text(s: dict) -> str:
    if s["ok"] == 0:
        return f"0/{s['n']}, best {s['best']:.0%}"
    if s["ok"] < s["n"]:
        return f"{s['ok']}/{s['n']}, at " + ", ".join(kilo(x) for x in s["reached"])
    return f"{s['ok']}/{s['n']}, median {kilo(s['median'])}"


def reached_median(s: dict) -> float:
    got = s["reached"]
    return st.median(got) if got else INF


def boundary_table(cells) -> list[str]:
    routes = [r for r in BOUNDARY_ROUTES if any(k[2] == r for k in cells)]
    out = ["| model | parameters | size | " + " | ".join(ROUTE_LABEL[r] for r in routes) + " |",
           "|---|---:|---|" + "---|" * len(routes)]
    for model in [m for m in BOUNDARY_MODELS if any(k[0] == m for k in cells)]:
        for size in sorted({k[1] for k in cells if k[0] == model}):
            row = [cell_text(summary(cells[(model, size, r)])) if (model, size, r) in cells else ""
                   for r in routes]
            params = next(summary(cells[k])["params"] for k in cells if k[0] == model)
            out.append(f"| {model} | {params / 1e6:.2f}M | {size}x{size} | " + " | ".join(row) + " |")
    return out


def svg_boundary_routes(cells, model: str = "L4d128") -> str:
    """Median steps to 90% against size, one line per route, log scale;
    a route that most seeds did not finish sits on the 'not reached' row."""
    W, H, L, R, Tp, B = 760, 410, 86, 200, 44, 52
    pw, ph = W - L - R, H - Tp - B
    sizes = sorted({k[1] for k in cells if k[0] == model})
    budget = max(summary(v)["budget"] for k, v in cells.items() if k[0] == model)
    import math
    lo, hi = math.log10(200), math.log10(budget)
    top = Tp + 36                                   # the "not reached" row sits above the axis
    sx = lambda s: L + pw * (sizes.index(s) + 0.5) / len(sizes)
    sy = lambda x: top - 18 if x == INF else top + (ph - 36) * (1 - (math.log10(x) - lo) / (hi - lo))
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="system-ui, sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="{L}" y="22" font-size="15" font-weight="600" fill="#191919">'
         f'Steps to 90% held-out exact, {model} (median of seeds)</text>',
         f'<text x="{L - 8}" y="{top - 14}" text-anchor="end" fill="#666666">not reached</text>',
         f'<line x1="{L}" x2="{L + pw}" y1="{top}" y2="{top}" stroke="#999999" stroke-dasharray="4 3"/>']
    for x in (250, 500, 1000, 2000, 5000, 10000, 20000, 40000):
        if x <= budget:
            o.append(f'<line x1="{L}" x2="{L + pw}" y1="{sy(x):.1f}" y2="{sy(x):.1f}" stroke="#e6e6e6"/>')
            o.append(f'<text x="{L - 8}" y="{sy(x) + 4:.1f}" text-anchor="end" fill="#666666">{kilo(x)}</text>')
    for s in sizes:
        o.append(f'<text x="{sx(s):.1f}" y="{Tp + ph + 18}" text-anchor="middle" fill="#666666">{s}x{s}</text>')
    o.append(f'<text x="{L + pw / 2}" y="{H - 10}" text-anchor="middle" fill="#666666">'
             f'operand digits (budget {budget:,} steps)</text>')
    ends = []
    for i, route in enumerate(BOUNDARY_ROUTES):
        pts = [(s, summary(cells[(model, s, route)])) for s in sizes if (model, s, route) in cells]
        if not pts:
            continue
        c = COLORS[i]
        # routes that did not reach sit side by side on the 'not reached' row
        px = lambda s, v: sx(s) + ((i - 1.5) * 9 if v["median"] == INF else 0)
        d = " ".join(f"{'M' if j == 0 else 'L'}{px(s, v):.1f},{sy(v['median']):.1f}" for j, (s, v) in enumerate(pts))
        o.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round"/>')
        for s, v in pts:
            filled = v["median"] < INF
            o.append(f'<circle cx="{px(s, v):.1f}" cy="{sy(v["median"]):.1f}" r="5" '
                     f'fill="{c if filled else "#ffffff"}" stroke="{c}" stroke-width="2">'
                     f'<title>{ROUTE_LABEL[route]}, {s}x{s}: {cell_text(v)}</title></circle>')
        ends.append([sy(pts[-1][1]["median"]), ROUTE_LABEL[route], c])
    ends.sort()
    for j in range(1, len(ends)):
        ends[j][0] = max(ends[j][0], ends[j - 1][0] + 15)
    for y, name, c in ends:
        o.append(f'<line x1="{L + pw + 6}" x2="{L + pw + 16}" y1="{y:.1f}" y2="{y:.1f}" stroke="{c}" stroke-width="2"/>')
        o.append(f'<text x="{L + pw + 20}" y="{y + 4:.1f}" fill="#191919">{name}</text>')
    o.append("</svg>")
    return "\n".join(o)


def svg_boundary_grid(cells, routes=("direct", "internalize", "trace")) -> str:
    """One panel per route, stacked: sizes down, models across (by
    parameters); the fill is the share of seeds that reached 90%, the text
    the median steps of those seeds or, where none did, the best accuracy."""
    models = [m for m in BOUNDARY_MODELS if any(k[0] == m for k in cells)]
    sizes = sorted({k[1] for k in cells})
    routes = [r for r in routes if any(k[2] == r for k in cells)]
    cw, rh, L, Tp = 82, 30, 56, 40
    head, gap = 44, 18                                   # panel title + model names; space between panels
    pw, panel = cw * len(models), 44 + rh * len(sizes)
    W = L + pw + 12
    H = Tp + len(routes) * (panel + gap) + 44
    fills = ["#eeeeee", "#c6dbf7", "#6ea8ec", "#1c5cad"]          # 0, 1/3, 2/3, 3/3 of seeds (one hue)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="system-ui, sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="{L}" y="22" font-size="15" font-weight="600" fill="#191919">'
         f'Which products each model learns, by route</text>']
    for p, route in enumerate(routes):
        y0 = Tp + p * (panel + gap)
        o.append(f'<text x="{L}" y="{y0 + 14}" font-size="13" font-weight="600" fill="#191919">'
                 f'{ROUTE_LABEL[route]}</text>')
        for j, m in enumerate(models):
            o.append(f'<text x="{L + cw * (j + 0.5)}" y="{y0 + head - 8}" text-anchor="middle" '
                     f'fill="#666666">{m}</text>')
        for i, sz in enumerate(sizes):
            y = y0 + head + rh * i
            o.append(f'<text x="{L - 8}" y="{y + 19}" text-anchor="end" fill="#666666">{sz}x{sz}</text>')
            for j, m in enumerate(models):
                if (m, sz, route) not in cells:
                    continue
                v = summary(cells[(m, sz, route)])
                share = v["ok"] / v["n"]
                fill = fills[min(3, round(share * 3))]
                ink = "#ffffff" if share > 0.5 else "#191919"
                label = kilo(reached_median(v)) if v["ok"] else f"{v['best']:.0%}"
                o.append(f'<rect x="{L + cw * j + 1}" y="{y + 1}" width="{cw - 2}" height="{rh - 2}" '
                         f'rx="4" fill="{fill}"><title>{m}, {sz}x{sz}, {ROUTE_LABEL[route]}: {cell_text(v)}'
                         f'</title></rect>')
                o.append(f'<text x="{L + cw * (j + 0.5)}" y="{y + 19}" text-anchor="middle" '
                         f'fill="{ink}">{label}</text>')
    ly = H - 36
    o.append(f'<text x="{L}" y="{ly + 11}" fill="#666666">seeds that reached 90% held-out exact:</text>')
    for k, f in enumerate(fills):
        o.append(f'<rect x="{L + 236 + k * 58}" y="{ly}" width="14" height="14" rx="3" fill="{f}"/>')
        o.append(f'<text x="{L + 256 + k * 58}" y="{ly + 11}" fill="#191919">{k}/3</text>')
    o.append(f'<text x="{L}" y="{ly + 30}" fill="#666666">text: median steps of the seeds that reached it, '
             f'or the best accuracy where none did</text>')
    o.append("</svg>")
    return "\n".join(o)


def main() -> None:
    IMG.mkdir(exist_ok=True)
    md = ["# Results (generated by analyze.py)", ""]
    cells = boundary_cells()
    if cells:
        md += ["## Boundary map: 90% held-out exact within the budget", "",
               "Each cell: seeds that reached 90%; then the median steps when all did, the "
               "steps of each seed that did, or the best accuracy when none did.", ""]
        md += boundary_table(cells) + [""]
        if any(k[0] == "L4d128" for k in cells):
            (IMG / "boundary_routes.svg").write_text(svg_boundary_routes(cells), encoding="utf-8")
        (IMG / "boundary_grid.svg").write_text(svg_boundary_grid(cells), encoding="utf-8")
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
