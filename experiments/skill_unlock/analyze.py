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


def target_key(run: dict) -> str:
    """The task a run is judged on: its trace, its direct answer, or (a
    thinking run) its one watched task."""
    if "exp" in run:
        return next(iter(run["steps_to"]))
    return "trace" if run["arm"] == "trace" else "direct"


def reach_of(run: dict) -> float:
    """Steps to 90% held-out exact on the route's own target, or INF."""
    x = first(run, target_key(run), 0.9)
    return INF if x is None else x


def best_of(run: dict) -> float:
    task = target_key(run)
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


def svg_boundary_grid(cells, routes=("direct", "internalize", "trace"), labels=ROUTE_LABEL,
                      title="Which products each model learns, by route") -> str:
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
         f'{title}</text>']
    for p, route in enumerate(routes):
        y0 = Tp + p * (panel + gap)
        o.append(f'<text x="{L}" y="{y0 + 14}" font-size="13" font-weight="600" fill="#191919">'
                 f'{labels[route]}</text>')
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
                         f'rx="4" fill="{fill}"><title>{m}, {sz}x{sz}, {labels[route]}: {cell_text(v)}'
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


# --- the mirror check and the thinking experiments ----------------------------

def mirror_table(old, new) -> list[str]:
    """Runs that reached 90%, all models pooled: the first split against the
    one that also holds a test pair's mirror out of training."""
    out = ["| product | route | test pair held out | its mirror held out too |", "|---|---|---|---|"]
    for size in sorted({k[1] for k in new}):
        for route in BOUNDARY_ROUTES:
            o = [summary(old[k]) for k in old if k[1] == size and k[2] == route]
            n = [summary(new[k]) for k in new if k[1] == size and k[2] == route]
            if n:
                out.append(f"| {size}x{size} | {ROUTE_LABEL[route]} | {sum(x['ok'] for x in o)} of "
                           f"{sum(x['n'] for x in o)} | {sum(x['ok'] for x in n)} of {sum(x['n'] for x in n)} |")
    return out


THINK_DETAILS = ("none", "products", "sums", "full")
THINK_LABEL = {"none": "answer only", "products": "the calls only (sum in one pass)",
               "sums": "the sums only (each call in one pass)", "full": "every step"}


def e1_cells() -> dict:
    """E1 runs by (model, size, detail); `none` and `full` are the boundary
    map's direct and trace runs (3x3 from the mirror-split rerun)."""
    cells: dict = {}
    for p in sorted((RES / "thinking").glob("e1_*.json")):
        _, model, size, detail, _ = p.stem.split("_")
        cells.setdefault((model, int(size.split("x")[0]), detail), []).append(
            json.loads(p.read_text(encoding="utf-8")))
    sizes = {k[1] for k in cells}
    for tag in ("boundary", "boundary_mirror"):
        for (model, size, route), runs in boundary_cells(tag).items():
            if size in sizes and route in ("direct", "trace") and (size == 3) == (tag == "boundary_mirror"):
                cells[(model, size, "none" if route == "direct" else "full")] = runs
    return cells


def output_chars(size: int, detail: str) -> float:
    from experiments.skill_unlock import tasks as T
    import random
    outs = [T.thought(random.Random(k), size, size, "train", detail)[1] for k in range(200)]
    return sum(map(len, outs)) / len(outs)


def e1_table(cells) -> list[str]:
    out = ["| model | size | " + " | ".join(THINK_LABEL[d] for d in THINK_DETAILS) + " |",
           "|---|---|" + "---|" * len(THINK_DETAILS)]
    for model in [m for m in BOUNDARY_MODELS if any(k[0] == m for k in cells)]:
        for size in sorted({k[1] for k in cells}):
            row = [cell_text(summary(cells[(model, size, d)])) if (model, size, d) in cells else ""
                   for d in THINK_DETAILS]
            out.append(f"| {model} | {size}x{size} | " + " | ".join(row) + " |")
    for size in sorted({k[1] for k in cells}):
        out.append(f"| output length | {size}x{size} | " +
                   " | ".join(f"{output_chars(size, d):.0f} characters" for d in THINK_DETAILS) + " |")
    return out


def thinking_runs(exp: str, tag: str = "thinking") -> dict:
    runs: dict = {}
    for p in sorted((RES / tag).glob(f"{exp}_*.json")):
        _, model, arm, _ = p.stem.split("_")
        runs.setdefault((model, arm), []).append(json.loads(p.read_text(encoding="utf-8")))
    return runs


def e2_groups() -> dict[str, list[tuple[int, int]]]:
    from experiments.skill_unlock.thinking import E2_HELD, E2_SHAPES
    trained = [s for s in E2_SHAPES if s not in E2_HELD]
    return {"small, trained": [s for s in trained if s[0] * s[1] <= 9],
            "large, trained": [s for s in trained if s[0] * s[1] > 9],
            "small, held out (2x4)": [s for s in E2_HELD if s[0] * s[1] <= 9],
            "large, held out (4x3, 5x2)": [s for s in E2_HELD if s[0] * s[1] > 9]}


def e2_stat(rs: list[dict], shapes, key: str) -> float:
    vals = [r["greedy"][f"{r['arm']}@{n}x{m}"][key] for r in rs for n, m in shapes]
    return sum(vals) / len(vals)


def e2_table(runs) -> list[str]:
    groups = e2_groups()
    out = ["| model | policy | " + " | ".join(f"right: {g}" for g in groups) +
           " | thinks: small | thinks: large | characters per answer |",
           "|---|---|" + "---:|" * (len(groups) + 3)]
    from experiments.skill_unlock.thinking import E2_POLICIES, E2_SHAPES
    small = [s for s in E2_SHAPES if s[0] * s[1] <= 9]
    large = [s for s in E2_SHAPES if s[0] * s[1] > 9]
    for model in [m for m in BOUNDARY_MODELS if any(k[0] == m for k in runs)]:
        for policy in E2_POLICIES:
            rs = runs.get((model, policy))
            if not rs:
                continue
            cells = [f"{e2_stat(rs, sh, 'answer'):.0%}" for sh in groups.values()]
            cells += [f"{e2_stat(rs, small, 'thinks'):.0%}", f"{e2_stat(rs, large, 'thinks'):.0%}",
                      f"{e2_stat(rs, E2_SHAPES, 'length'):.0f}"]
            out.append(f"| {model} | {policy} | " + " | ".join(cells) + " |")
    return out


def svg_e2(runs, model: str = "L4d128") -> str:
    """Answers right per shape (rows: digits of a, columns: digits of b), one
    panel per policy; a held-out shape has a dashed outline, and T marks a
    shape the model thinks on."""
    from experiments.skill_unlock.thinking import E2_HELD, E2_POLICIES
    policies = [p for p in E2_POLICIES if (model, p) in runs]
    cw, L, Tp, gap = 52, 40, 70, 34
    pw = cw * 4
    W, H = L + len(policies) * (pw + gap), Tp + cw * 4 + 70
    ramp = ["#f2f2f2", "#dbe8fb", "#b4cff5", "#86b1ee", "#5a91e3", "#2f6fd0", "#1c56ad"]
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="system-ui, sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="{L}" y="22" font-size="15" font-weight="600" fill="#191919">'
         f'Answers right after 20,000 steps, {model}, by shape (greedy decoding)</text>']
    for p, policy in enumerate(policies):
        x0 = L + p * (pw + gap)
        o.append(f'<text x="{x0}" y="{Tp - 26}" font-size="13" font-weight="600" fill="#191919">{policy}</text>')
        for j in range(4):
            o.append(f'<text x="{x0 + cw * (j + 0.5)}" y="{Tp - 8}" text-anchor="middle" fill="#666666">×{j + 2}</text>')
        for i in range(4):
            if p == 0:
                o.append(f'<text x="{L - 8}" y="{Tp + cw * i + cw / 2 + 4}" text-anchor="end" fill="#666666">{i + 2}</text>')
            for j in range(4):
                n, m = i + 2, j + 2
                rs = runs[(model, policy)]
                acc = e2_stat(rs, [(n, m)], "answer")
                thinks = e2_stat(rs, [(n, m)], "thinks")
                fill = ramp[min(len(ramp) - 1, int(acc * (len(ramp) - 1) + 0.5))]
                ink = "#ffffff" if acc > 0.6 else "#191919"
                held = (n, m) in E2_HELD
                dash = ' stroke="#191919" stroke-width="2" stroke-dasharray="4 3"' if held else ""
                o.append(f'<rect x="{x0 + cw * j + 1}" y="{Tp + cw * i + 1}" width="{cw - 2}" height="{cw - 2}" '
                         f'rx="4" fill="{fill}"{dash}><title>{n}x{m}, {policy}: {acc:.0%} right, '
                         f'thinks {thinks:.0%}{", held out" if held else ""}</title></rect>')
                o.append(f'<text x="{x0 + cw * (j + 0.5)}" y="{Tp + cw * i + cw / 2 + 1}" text-anchor="middle" '
                         f'fill="{ink}">{acc:.0%}</text>')
                if thinks > 0.5:
                    o.append(f'<text x="{x0 + cw * (j + 0.5)}" y="{Tp + cw * i + cw / 2 + 15}" text-anchor="middle" '
                             f'font-size="10" fill="{ink}">thinks</text>')
    ly = Tp + cw * 4 + 26
    o.append(f'<text x="{L}" y="{ly}" fill="#666666">rows: digits of the first number; columns: of the second. '
             f'Dashed: a shape never trained (2x4, 4x3, 5x2).</text>')
    o.append(f'<text x="{L}" y="{ly + 18}" fill="#666666">adaptive thinks only past 3x3 (n·m &gt; 9); '
             f'mean of 3 seeds, 512 held-out pairs per shape.</text>')
    o.append("</svg>")
    return "\n".join(o)


def e3_table(runs) -> list[str]:
    from experiments.skill_unlock.thinking import E3_POSITIONS, E3_TEST
    out = ["| model | positions | " + " | ".join(f"{n}x{m}" + (" (seen)" if (n, m) == (4, 4) else "")
                                             for n, m in E3_TEST) + " | first wrong line, longer shapes |",
           "|---|---|" + "---:|" * len(E3_TEST) + "---|"]
    for model in [m for m in BOUNDARY_MODELS if any(k[0] == m for k in runs)]:
        for pos in E3_POSITIONS:
            rs = runs.get((model, pos))
            if not rs:
                continue
            cells = []
            for n, m in E3_TEST:
                vals = [r["greedy"][f"full@{n}x{m}"]["exact"] for r in rs]
                cells.append(f"{sum(vals) / len(vals):.0%} (best {max(vals):.0%})")
            wrong: dict = {}
            for r in rs:
                for (n, m) in E3_TEST[1:]:
                    for k, v in r["greedy"][f"full@{n}x{m}"].get("first_wrong", {}).items():
                        wrong[k] = wrong.get(k, 0) + v
            total = sum(wrong.values()) or 1
            top = ", ".join(f"{k} {v / total:.0%}" for k, v in sorted(wrong.items(), key=lambda kv: -kv[1]) if v)
            out.append(f"| {model} | {pos} | " + " | ".join(cells) + f" | {top} |")
    return out


E4_LABEL = {"full": "every step", "nocopy": "no operand copies", "sums": "the sums only"}
E4_POS_LABEL = {"rope": "rotary", "rope+digit": "rotary + digit places",
                "none+digit": "no positions + digit places"}


def e4_groups() -> list[tuple[str, list[tuple[int, int]]]]:
    from experiments.skill_unlock.thinking import E4_HELD, E4_LONGER, E4_SEEN
    return [("trained", E4_SEEN), ("held out", E4_HELD), ("longer", E4_LONGER)]


def e4_exact(rs: list[dict], detail: str, n: int, m: int) -> list[float]:
    return [r["greedy"][f"{detail}@{n}x{m}"]["exact"] for r in rs]


def e4_arms(runs) -> list[tuple[str, str, list[dict]]]:
    from experiments.skill_unlock.thinking import E4_DETAILS, E4_POSITIONS
    return [(d, pos, runs[(m, f"{d}-{pos}")]) for d in E4_DETAILS for pos in E4_POSITIONS
            for m in {k[0] for k in runs} if (m, f"{d}-{pos}") in runs]


def e4_table(runs) -> list[str]:
    shapes = [s for _, group in e4_groups() for s in group]
    out = ["| trace | positions | " + " | ".join(f"{n}x{m} ({g})" for g, group in e4_groups()
                                                  for n, m in group) + " | first wrong line, 6x6 7x7 3x6 |",
           "|---|---|" + "---:|" * len(shapes) + "---|"]
    for detail, pos, rs in e4_arms(runs):
        cells = []
        for n, m in shapes:
            vals = e4_exact(rs, detail, n, m)
            lo, hi = min(vals), max(vals)
            cells.append(f"{lo:.0%}" if f"{lo:.0%}" == f"{hi:.0%}"
                         else f"{sum(vals) / len(vals):.0%} ({lo:.0%}–{hi:.0%})")
        wrong: dict = {}
        for r in rs:
            for n, m in ((6, 6), (7, 7), (3, 6)):
                for k, v in r["greedy"][f"{detail}@{n}x{m}"]["first_wrong"].items():
                    wrong[k] = wrong.get(k, 0) + v
        total = sum(wrong.values()) or 1
        top = ", ".join(f"{k} {v / total:.0%}" for k, v in sorted(wrong.items(), key=lambda kv: -kv[1]) if v)
        out.append(f"| {E4_LABEL[detail]} | {E4_POS_LABEL[pos]} | " + " | ".join(cells) + f" | {top} |")
    return out


def svg_e4(runs) -> str:
    """Whole outputs right per test shape (columns) for each trace and
    position scheme (rows), mean of the seeds."""
    groups = e4_groups()
    arms = e4_arms(runs)
    cw, ch, L, Tp, gap = 58, 30, 330, 84, 14
    W = L + sum(len(g) for _, g in groups) * cw + gap * (len(groups) - 1) + 20
    H = Tp + ch * len(arms) + 60
    ramp = ["#f2f2f2", "#dbe8fb", "#b4cff5", "#86b1ee", "#5a91e3", "#2f6fd0", "#1c56ad"]
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="system-ui, sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         '<text x="20" y="24" font-size="15" font-weight="600" fill="#191919">'
         'Thinking on 22 shapes at once: whole outputs right on shapes never trained</text>']
    x = L
    cols = []
    for g, group in groups:
        o.append(f'<text x="{x}" y="{Tp - 30}" font-size="13" font-weight="600" fill="#191919">{g}</text>')
        for n, m in group:
            o.append(f'<text x="{x + cw / 2}" y="{Tp - 10}" text-anchor="middle" fill="#666666">{n}x{m}</text>')
            cols.append((x, n, m))
            x += cw
        x += gap
    for i, (detail, pos, rs) in enumerate(arms):
        y = Tp + ch * i
        o.append(f'<text x="{L - 10}" y="{y + ch / 2 + 4}" text-anchor="end" fill="#191919">'
                 f'{E4_LABEL[detail]}, {E4_POS_LABEL[pos]}</text>')
        for x0, n, m in cols:
            vals = e4_exact(rs, detail, n, m)
            acc = sum(vals) / len(vals)
            fill = ramp[min(len(ramp) - 1, int(acc * (len(ramp) - 1) + 0.5))]
            ink = "#ffffff" if acc > 0.6 else "#191919"
            o.append(f'<rect x="{x0 + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="4" fill="{fill}">'
                     f'<title>{n}x{m}, {E4_LABEL[detail]}, {E4_POS_LABEL[pos]}: {acc:.0%} '
                     f'(seeds {", ".join(f"{v:.0%}" for v in vals)})</title></rect>')
            o.append(f'<text x="{x0 + cw / 2}" y="{y + ch / 2 + 4}" text-anchor="middle" fill="{ink}">{acc:.0%}</text>')
    ly = Tp + ch * len(arms) + 26
    o.append(f'<text x="20" y="{ly}" fill="#666666">L8d128, trained on n, m = 1..5 except 4x3, 2x5, 5x3, '
             f'20,000 steps; greedy decoding, 512 held-out pairs per shape, mean of 3 seeds.</text>')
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
    mirror = boundary_cells("boundary_mirror")
    if mirror and cells:
        md += ["## Boundary map, 2x2 and 3x3: a test pair's mirror held out too", "",
               "Runs that reached 90% within 40,000 steps, all six models pooled.", ""]
        md += mirror_table(cells, mirror) + ["", "Per model, mirror held out too:", ""]
        md += boundary_table(mirror) + [""]
    e1 = e1_cells()
    if any(k[2] in ("sums", "products") for k in e1):
        md += ["## Thinking E1: how much of the trace a model must write", "",
               "Each cell: seeds that reached 90% held-out exact within 20,000 steps (40,000 for "
               "the answer only and every step, which come from the boundary map).", ""]
        md += e1_table(e1) + [""]
        (IMG / "thinking_detail.svg").write_text(svg_boundary_grid(
            e1, routes=THINK_DETAILS, labels=THINK_LABEL,
            title="How much of the trace each model must write"), encoding="utf-8")
    e2 = thinking_runs("e2")
    if e2:
        md += ["## Thinking E2: thinking only past the boundary", "",
               "Greedy decoding after 20,000 steps, 512 held-out pairs per shape, mean of the seeds.", ""]
        md += e2_table(e2) + [""]
        if any(k[0] == "L4d128" for k in e2):
            (IMG / "thinking_choice.svg").write_text(svg_e2(e2), encoding="utf-8")
    e3 = thinking_runs("e3")
    if e3:
        md += ["## Thinking E3: thinking on longer numbers than trained", "",
               "Trained on n, m = 2..4 for 20,000 steps; greedy decoding, whole output exact, "
               "512 held-out pairs per shape, mean of the seeds (best seed).", ""]
        md += e3_table(e3) + [""]
    e4 = thinking_runs("e4", "thinking_shapes")
    if e4:
        md += ["## Thinking E4: 22 shapes at once, three held out, four longer", "",
               "L8d128, 20,000 steps; greedy decoding, whole output exact, 512 held-out pairs per "
               "shape, mean of 3 seeds (lowest–highest seed).", ""]
        md += e4_table(e4) + [""]
        (IMG / "thinking_shapes.svg").write_text(svg_e4(e4), encoding="utf-8")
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
