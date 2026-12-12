"""Draw the experiment's charts as SVG (standard library only, like the
rest of the repository's pictures):

    python -m experiments.symbolic_foundations.charts

- img/dependency-graph.svg: the hypothesised prerequisite graph,
  layered by level (every arrow is an edge an ablation run can remove).
- img/results.svg: mean token and exact-answer accuracy per matrix
  condition, from results/matrix.json.

Data: DATA.md section 8 (graph source). Verify: VERIFY.md step 12.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from experiments.symbolic_foundations.cases import CASES, LEVEL_ORDER

HERE = Path(__file__).resolve().parent
LEVEL_COLOUR = {"L0": "#7fb069", "L1": "#e0a100", "L2": "#4d96ff",
                "L3": "#e76f51", "L4": "#9b5de5"}


def esc(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


def dependency_graph() -> str:
    by_level: dict[str, list[str]] = {lvl: [] for lvl in LEVEL_ORDER}
    for case, (lvl, _i, _p) in CASES.items():
        by_level[lvl].append(case)
    width, row_h, pad = 1680, 190, 30
    height = pad * 2 + row_h * len(LEVEL_ORDER)
    pos: dict[str, tuple[float, float]] = {}
    rows = []
    for li, lvl in enumerate(LEVEL_ORDER):
        cases = by_level[lvl]
        slot = (width - 2 * pad) / max(1, len(cases))
        y = pad + li * row_h + row_h // 2
        for i, case in enumerate(cases):
            pos[case] = (pad + slot * (i + 0.5), y)
        bw, bh = slot - 8, 34
        labels = "".join(
            f'<rect x="{pos[c][0]-bw/2:.0f}" y="{y-bh/2:.0f}" width="{bw:.0f}" height="{bh}" '
            f'rx="6" fill="{LEVEL_COLOUR[lvl]}" fill-opacity="0.25" stroke="{LEVEL_COLOUR[lvl]}"/>'
            f'<text x="{pos[c][0]:.0f}" y="{y+4:.0f}" text-anchor="middle" '
            f'font-size="11" font-family="sans-serif">{esc(c)}</text>'
            for c in cases)
        rows.append(
            f'<text x="{pad}" y="{pad + li*row_h + 22}" font-size="15" font-weight="bold" '
            f'font-family="sans-serif" fill="{LEVEL_COLOUR[lvl]}">{lvl}</text>{labels}')
    edges = []
    for case, (_lvl, _i, prereq) in CASES.items():
        x2, y2 = pos[case]
        for p in prereq:
            x1, y1 = pos[p]
            edges.append(
                f'<path d="M {x1:.0f} {y1+17:.0f} C {x1:.0f} {y1+60:.0f}, {x2:.0f} {y2-60:.0f}, '
                f'{x2:.0f} {y2-17:.0f}" fill="none" stroke="#888" stroke-opacity="0.45"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
            f'<rect width="100%" height="100%" fill="white"/>'
            f'<text x="{pad}" y="20" font-size="16" font-weight="bold" font-family="sans-serif">'
            f'Symbolic foundations: hypothesised prerequisite graph, by level</text>'
            f'{"".join(edges)}{"".join(rows)}</svg>')


def results_chart(matrix_path: Path) -> str:
    data = json.loads(matrix_path.read_text(encoding="utf-8"))
    names = list(data)
    width, height, pad = 980, 460, 60
    plot_w = width - 2 * pad - 60
    grid = ""
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = height - pad - frac * 300
        grid += (f'<line x1="{pad}" y1="{y:.0f}" x2="{pad+plot_w}" y2="{y:.0f}" stroke="#ddd"/>'
                 f'<text x="{pad-6}" y="{y+4:.0f}" text-anchor="end" font-size="11" '
                 f'font-family="sans-serif">{frac:.2f}</text>')
    slot = plot_w / max(1, len(names))
    bars = ""
    for i, name in enumerate(names):
        final = data[name]["final"]
        for j, (key, colour) in enumerate((("mean_token", "#4d96ff"), ("mean", "#e76f51"))):
            v = final.get(key) or 0.0
            h = v * 300
            x = pad + slot * i + slot * 0.18 + j * slot * 0.32
            bars += (f'<rect x="{x:.0f}" y="{height-pad-h:.0f}" width="{slot*0.28:.0f}" '
                     f'height="{h:.0f}" fill="{colour}"><title>{esc(name)} {key} {v}</title></rect>')
        bars += (f'<text x="{pad + slot*(i+0.5):.0f}" y="{height-pad+18}" text-anchor="middle" '
                 f'font-size="12" font-family="sans-serif">{esc(name)}</text>')
    legend = ('<rect x="700" y="24" width="12" height="12" fill="#4d96ff"/>'
              '<text x="716" y="34" font-size="12" font-family="sans-serif">answer-token accuracy</text>'
              '<rect x="700" y="42" width="12" height="12" fill="#e76f51"/>'
              '<text x="716" y="52" font-size="12" font-family="sans-serif">exact-answer accuracy</text>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="white"/>'
            f'<text x="{pad}" y="30" font-size="16" font-weight="bold" font-family="sans-serif">'
            f'Mean accuracy per condition (held-out test records)</text>{grid}{bars}{legend}</svg>')


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    img = HERE / "img"
    img.mkdir(parents=True, exist_ok=True)
    (img / "dependency-graph.svg").write_text(dependency_graph(), encoding="utf-8")
    matrix = HERE / "results" / "matrix.json"
    if matrix.exists():
        (img / "results.svg").write_text(results_chart(matrix), encoding="utf-8")
        print("img/dependency-graph.svg, img/results.svg")
    else:
        print("img/dependency-graph.svg (no results/matrix.json yet)")


if __name__ == "__main__":
    main()
