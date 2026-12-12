"""Per-case learning-curve SVGs (test content accuracy vs repetitions).

    python -m experiments.symbolic_foundations.curve_charts

One SVG per case in img/curves/<case>.svg: S and L curves over the
screen checkpoints (10/30/90/270 repetitions, log x-axis), threshold
lines at 0.5 (partial) and 0.8 (learnable). CURVES.md indexes them by
level with the verdicts. Regenerate after any learnable.py rerun;
REPORT §13's generated table links here per case. Standard library only.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from experiments.symbolic_foundations.cases import CASES, DESCRIBE, LEVEL_ORDER

HERE = Path(__file__).resolve().parent
COLOUR = {"S": "#4d96ff", "L": "#e76f51"}


def curve_svg(case: str, series: list) -> str:
    """series: [(label, run, colour, dasharray-or-None), ...]"""
    W, H, L, R, T, B = 680, 400, 56, 20, 44, 48
    x0, x1 = L, W - R
    y0, y1 = H - B, T
    lo, hi = math.log10(8), math.log10(1200)

    def X(rep):
        return x0 + (math.log10(rep) - lo) / (hi - lo) * (x1 - x0)

    def Y(v):
        return y1 + (1 - v) * (y0 - y1)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{L}" y="24" font-size="16" font-weight="bold" font-family="sans-serif">'
             f'{case} ({CASES[case][0]}) — test content accuracy vs repetitions</text>']
    for v in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = Y(v)
        parts.append(f'<line x1="{x0}" y1="{y:.0f}" x2="{x1}" y2="{y:.0f}" stroke="#e5e5e5"/>'
                     f'<text x="{x0-6}" y="{y+4:.0f}" text-anchor="end" font-size="11" '
                     f'font-family="sans-serif">{v:.2f}</text>')
    for v, label, colour in ((0.5, "partial 0.5", "#999"), (0.8, "learnable 0.8", "#2e7d32")):
        y = Y(v)
        parts.append(f'<line x1="{x0}" y1="{y:.0f}" x2="{x1}" y2="{y:.0f}" stroke="{colour}" '
                     f'stroke-dasharray="5 4"/>'
                     f'<text x="{x1-4}" y="{y-5:.0f}" text-anchor="end" font-size="11" '
                     f'fill="{colour}" font-family="sans-serif">{label}</text>')
    for rep in (10, 30, 90, 270, 810):
        x = X(rep)
        parts.append(f'<line x1="{x:.0f}" y1="{y1}" x2="{x:.0f}" y2="{y0}" stroke="#f0f0f0"/>'
                     f'<text x="{x:.0f}" y="{y0+16}" text-anchor="middle" font-size="11" '
                     f'font-family="sans-serif">{rep}</text>')
    parts.append(f'<text x="{(x0+x1)//2}" y="{H-6}" text-anchor="middle" font-size="12" '
                 f'font-family="sans-serif">repetitions (epochs over the 192-record pool, log scale)</text>')
    for idx, (label, r, colour, dash) in enumerate(series):
        if not r:
            continue
        pts = [(X(c["repetitions"]), Y(c["test_content"])) for c in r["curve"]]
        line = " ".join(f"{x:.0f},{y:.0f}" for x, y in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{line}" fill="none" stroke="{colour}" '
                     f'stroke-width="2.5"{dash_attr}/>')
        for (x, y), c in zip(pts, r["curve"]):
            parts.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="4" fill="{colour}">'
                         f'<title>{label} {c["repetitions"]:.0f} reps: {c["test_content"]:.2f}</title></circle>')
        lx, ly = pts[-1]
        dy = idx * 13 - 12
        parts.append(f'<text x="{lx+8:.0f}" y="{ly+4+dy:.0f}" font-size="11" font-weight="bold" '
                     f'fill="{colour}" font-family="sans-serif">'
                     f'{label} {r["best_test_content"]:.2f} {r["verdict"]}</text>')
    ly = y1 + 8
    for label, _r, colour, dash in series:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{x0+10}" y1="{ly+6}" x2="{x0+22}" y2="{ly+6}" '
                     f'stroke="{colour}" stroke-width="3"{dash_attr}/>'
                     f'<text x="{x0+26}" y="{ly+10}" font-size="12" font-family="sans-serif">{label}</text>')
        ly += 18
    parts.append("</svg>")
    return "".join(parts)


def _slug(heading: str) -> str:
    # GitHub's slugger: lowercase, drop punctuation (incl. the em dash),
    # then every remaining space becomes a hyphen — collapsing runs
    # would turn the em-dash gap into one hyphen and break the anchor.
    import re
    return re.sub(r"[^\w\s-]", "", heading.lower()).strip().replace(" ", "-")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    data = json.loads((HERE / "results" / "learnable.json").read_text(encoding="utf-8"))
    runs = {(r["case"], r["size"]): r for r in data["runs"]}

    def load_extra(name):
        p = HERE / "results" / name
        if not p.exists():
            return {}
        return {(r["case"], r["size"]): r
                for r in json.loads(p.read_text(encoding="utf-8"))["runs"]}

    long_s = load_extra("learnable_long.json")
    long_l = load_extra("learnable_Llong.json")
    rope = load_extra("learnable_rope.json")
    think = load_extra("learnable_think.json")
    out = HERE / "img" / "curves"
    out.mkdir(parents=True, exist_ok=True)

    def fmt(r):
        return "pending" if r is None else (
            f"{r['best_test_content']:.2f} {r['verdict']} "
            f"(opt {r['optimal_repetitions']:.0f} reps)")

    doc = ["# Learning curves per case", "",
           "Generated by `curve_charts.py` from `results/learnable.json`. "
           "Each chart: held-out content accuracy vs repetitions "
           "(10/30/90/270, log scale), sizes S (~0.9M, blue) and L "
           "(~2.4M, orange); dashed lines are the verdict thresholds "
           "(partial 0.5, learnable 0.8). Where run, extra series are "
           "overlaid: dashed = extended budget to 810 repetitions "
           "(S-long / L-long), dotted green = RoPE positions (S only), "
           "dotted purple = chat_think rendering (S only). Cases are grouped by level "
           "in curriculum order; the verdict under each chart is the "
           "best checkpoint reached (see REPORT §13 for definitions).", "",
           "## Contents", ""]
    for level in LEVEL_ORDER:
        doc.append(f"### {level}")
        doc.append("")
        for case, (lvl, _i, _p) in CASES.items():
            if lvl == level:
                doc.append(f"- [`{case}`](#{_slug(f'{case} — {DESCRIBE[case]}')})")
        doc.append("")
    for level in LEVEL_ORDER:
        doc += [f"## {level}", ""]
        for case, (lvl, _i, _p) in CASES.items():
            if lvl != level:
                continue
            series = [
                ("S", runs.get((case, "S")), COLOUR["S"], None),
                ("L", runs.get((case, "L")), COLOUR["L"], None),
                ("S-long", long_s.get((case, "S")), COLOUR["S"], "7 4"),
                ("L-long", long_l.get((case, "L")), COLOUR["L"], "7 4"),
                ("S-rope", rope.get((case, "S")), "#2e7d32", "2 3"),
                ("S-think", think.get((case, "S")), "#9b5de5", "2 3"),
            ]
            series = [x for x in series if x[1]]
            (out / f"{case}.svg").write_text(curve_svg(case, series), encoding="utf-8")
            s, l = runs.get((case, "S")), runs.get((case, "L"))
            extras = " · ".join(f"{label}: {fmt(r)}" for label, r, _c, _d in series[2:])
            card_anchor = _slug(f"{case} — {DESCRIBE[case]}")
            verdict_line = f"**S:** {fmt(s)} · **L:** {fmt(l)}"
            if extras:
                verdict_line += f" · {extras}"
            doc += [
                f"### `{case}` — {DESCRIBE[case]}",
                "",
                verdict_line,
                "",
                f"Dataset: [case card in CATALOGUE.md](CATALOGUE.md#{card_anchor})",
                "",
                f"![{case} learning curve](img/curves/{case}.svg)",
                "",
            ]
    (HERE / "CURVES.md").write_text("\n".join(doc), encoding="utf-8")
    print(f"{len(list(out.glob('*.svg')))} curve SVGs + CURVES.md (embedded)")


if __name__ == "__main__":
    main()
