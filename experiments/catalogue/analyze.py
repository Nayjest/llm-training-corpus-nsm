"""Tables and charts of the catalogue experiments, from their result JSONs.

    python -m experiments.catalogue.analyze      # results/summary.md and img/*.svg
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

from experiments.catalogue import cases as P
from experiments.catalogue.run import ARMS, SKILLS

HERE = Path(__file__).resolve().parent
RES, IMG = HERE / "results", HERE / "img"
PILOT = json.loads((HERE / "pilot_screen.json").read_text(encoding="utf-8"))["cases"]
LEVELS = P.LEVEL_ORDER
ARM_LABEL = {"canonical": "one English prompt", "lsb": "numbers reversed",
             "surface": "4 languages, 6 headers"}


def load(tag: str, exp: str) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / tag).glob(f"{exp}_*.json"))]


def c1_cells(runs: list[dict]) -> dict[tuple[str, str], list[dict]]:
    cells: dict = {}
    for r in runs:
        cells.setdefault((r["skill"], r["arm"]), []).append(r)
    return cells


def reached(rs: list[dict]) -> list[int]:
    return [r["steps_to"]["0.9"] for r in rs if r["steps_to"]["0.9"] is not None]


def passes(rs: list[dict]) -> bool:
    """A skill is learned in an arm when at least 2 of its 3 seeds reach 90%."""
    return len(reached(rs)) >= 2


def kilo(x: float) -> str:
    return f"{x / 1000:.1f}k" if x >= 1000 else f"{x:.0f}"


def cell_text(rs: list[dict]) -> str:
    if not rs:
        return ""
    got = reached(rs)
    if len(got) == len(rs):
        return f"{len(got)}/{len(rs)}, {kilo(st.median(got))}"
    if got:
        return f"{len(got)}/{len(rs)}, {', '.join(kilo(x) for x in sorted(got))}"
    return f"0/{len(rs)}, best {max(r['best'] for r in rs):.0%}"


def level_table(cells) -> list[str]:
    out = ["| level | skills | pilot: learnable / partial / not | " +
           " | ".join(f"learned, {ARM_LABEL[a]}" for a in ARMS) + " |",
           "|---|---:|---|" + "---:|" * len(ARMS)]
    for lvl in LEVELS:
        skills = [s for s in SKILLS if P.CASES[s][0] == lvl]
        verdicts = [PILOT[s]["S_verdict"] for s in skills]
        pilot = " / ".join(str(verdicts.count(v)) for v in ("learnable", "partial", "not_at_budget"))
        row = [f"{sum(passes(cells.get((s, a), [])) for s in skills)}" for a in ARMS]
        out.append(f"| {lvl} | {len(skills)} | {pilot} | " + " | ".join(row) + " |")
    total = [f"**{sum(passes(cells.get((s, a), [])) for s in SKILLS)}**" for a in ARMS]
    allv = [PILOT[s]["S_verdict"] for s in SKILLS]
    pilot = " / ".join(str(allv.count(v)) for v in ("learnable", "partial", "not_at_budget"))
    out.append(f"| all | {len(SKILLS)} | {pilot} | " + " | ".join(total) + " |")
    return out


def skill_table(cells) -> list[str]:
    out = ["| skill | level | kind | pilot best (S) | " + " | ".join(ARM_LABEL[a] for a in ARMS) +
           " | longer inputs, one prompt | majority baseline |",
           "|---|---|---|---:|" + "---|" * len(ARMS) + "---:|---:|"]
    for s in SKILLS:
        rs0 = next((cells[(s, a)] for a in ARMS if (s, a) in cells), None)
        if rs0 is None:
            continue
        kind = rs0[0]["kind"] + (", trace" if rs0[0]["trace"] else "")
        can = cells.get((s, "canonical"), [])
        longer = f"{st.mean(r['longer'] for r in can):.0%}" if can else ""
        base = f"{st.mean(r['baseline'] for r in can):.0%}" if can else ""
        out.append(f"| `{s}` | {P.CASES[s][0]} | {kind} | {PILOT[s]['S_best']:.2f} ({PILOT[s]['S_verdict']}) | " +
                   " | ".join(cell_text(cells.get((s, a), [])) for a in ARMS) + f" | {longer} | {base} |")
    return out


def svg_map(cells) -> str:
    """One row per skill, grouped by level: median steps to 90% in each arm
    (darker is faster), or the best accuracy when fewer than 2 of 3 seeds
    got there."""
    rows = [s for lvl in LEVELS for s in SKILLS if P.CASES[s][0] == lvl]
    rh, L, Tp, cw = 17, 190, 78, 120
    W, H = L + cw * (len(ARMS) + 1) + 30, Tp + rh * len(rows) + 16 * len(LEVELS) + 50
    fast = ["#1c56ad", "#2f6fd0", "#5a91e3", "#86b1ee", "#b4cff5"]   # <500, <1k, <2.5k, <5k, else
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="system-ui, sans-serif" font-size="11">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         '<text x="16" y="24" font-size="15" font-weight="600" fill="#191919">'
         "The pilot's 81 skills, each trained alone: steps to 90% held-out exact</text>",
         '<text x="16" y="42" fill="#666666">0.8M parameters, fresh records, 3 seeds, 10,000-step budget; '
         'the pilot column is its screen (192 records, content accuracy).</text>']
    heads = ["pilot screen"] + [ARM_LABEL[a] for a in ARMS]
    for j, h in enumerate(heads):
        o.append(f'<text x="{L + cw * j + cw / 2}" y="{Tp - 10}" text-anchor="middle" fill="#191919" '
                 f'font-weight="600">{h}</text>')
    y = Tp
    for lvl in LEVELS:
        o.append(f'<text x="16" y="{y + 12}" font-weight="600" fill="#191919">{lvl}</text>')
        y += 16
        for s in [s for s in rows if P.CASES[s][0] == lvl]:
            o.append(f'<text x="{L - 8}" y="{y + rh / 2 + 4}" text-anchor="end" fill="#191919">{s}</text>')
            pv = PILOT[s]
            pf = {"learnable": "#d9d9d9", "partial": "#efefef", "not_at_budget": "#ffffff"}[pv["S_verdict"]]
            o.append(f'<rect x="{L + 2}" y="{y + 1}" width="{cw - 4}" height="{rh - 2}" rx="3" fill="{pf}" '
                     f'stroke="#d0d0d0"><title>{s}, pilot: {pv["S_best"]:.2f} content accuracy, '
                     f'{pv["S_verdict"]}</title></rect>')
            o.append(f'<text x="{L + cw / 2}" y="{y + rh / 2 + 4}" text-anchor="middle" fill="#333333">'
                     f'{pv["S_best"]:.2f}</text>')
            for j, a in enumerate(ARMS, start=1):
                rs = cells.get((s, a), [])
                x0 = L + cw * j
                if not rs:
                    continue
                got = reached(rs)
                if len(got) >= 2:
                    med = st.median(got)
                    k = 0 if med < 500 else 1 if med < 1000 else 2 if med < 2500 else 3 if med < 5000 else 4
                    fill, ink, label = fast[k], ("#ffffff" if k < 3 else "#191919"), f"{kilo(med)} ({len(got)}/{len(rs)})"
                else:
                    best = max(r["best"] for r in rs)
                    fill, ink, label = "#fbe3d6", "#191919", f"best {best:.0%}"
                o.append(f'<rect x="{x0 + 2}" y="{y + 1}" width="{cw - 4}" height="{rh - 2}" rx="3" '
                         f'fill="{fill}"><title>{s}, {ARM_LABEL[a]}: {cell_text(rs)}</title></rect>')
                o.append(f'<text x="{x0 + cw / 2}" y="{y + rh / 2 + 4}" text-anchor="middle" '
                         f'fill="{ink}">{label}</text>')
            y += rh
    o.append(f'<text x="16" y="{H - 16}" fill="#666666">blue: median steps to 90% where at least 2 of 3 seeds '
             f'got there (darker is faster); orange: best accuracy where fewer did.</text>')
    o.append("</svg>")
    return "\n".join(o)


def main() -> None:
    IMG.mkdir(exist_ok=True)
    md = ["# Catalogue results (generated by analyze.py)", ""]
    c1 = c1_cells(load("c1", "c1"))
    if c1:
        md += ["## C1: each skill alone", "",
               "A skill counts as learned in an arm when at least 2 of 3 seeds reach 90% held-out "
               "exact within 10,000 steps. The pilot's verdicts are its screen (fixed pool of 192 "
               "records, content accuracy at most 405 steps).", ""]
        md += level_table(c1) + [""]
        md += ["Per skill: seeds that reached 90%, then the median steps when all did, the steps of "
               "each that did, or the best accuracy. `longer` is the one-prompt arm's final accuracy "
               "on the pilot's extrapolate scale; `baseline` the share of the test whose answer is "
               "the most common one.", ""]
        md += skill_table(c1) + [""]
        (IMG / "c1_map.svg").write_text(svg_map(c1), encoding="utf-8")
    (RES / "summary.md").parent.mkdir(exist_ok=True)
    (RES / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
