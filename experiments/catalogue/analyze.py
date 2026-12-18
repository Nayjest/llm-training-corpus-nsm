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


# --------------------------------------------------------------- C2

BUDGET = 10_000


def med(xs: list[int | None]) -> float | None:
    """Median steps to 90%, a run that never got there counted at the
    budget; None when fewer than 2 runs got there."""
    got = [x for x in xs if x is not None]
    if len(got) < 2 and len(got) < len(xs):
        return None
    return st.median([x if x is not None else BUDGET for x in xs])


def steps_text(x: float | None, rs: list) -> str:
    if not rs:
        return ""
    return f">{kilo(BUDGET)}" if x is None else kilo(x)


def c2_rows(c1: dict, c2_runs: list[dict]) -> list[dict]:
    """One row per target that has its C2 runs: scratch (C1 canonical),
    prerequisites first (all phases, and the target phase alone), and the
    scrambled control's target phase, as medians over seeds."""
    by: dict = {}
    for r in c2_runs:
        by.setdefault((r["skill"], r["arm"]), []).append(r)
    rows = []
    for s in SKILLS:
        pre, scr = by.get((s, "prereq"), []), by.get((s, "scrambled"), [])
        if not pre:
            continue
        scratch_runs = c1.get((s, "canonical"), [])
        row = {"skill": s, "needs": pre[0]["needs"], "level": P.CASES[s][0],
               "scratch_runs": scratch_runs, "pre_runs": pre, "scr_runs": scr,
               "scratch": med([r["steps_to"]["0.9"] for r in scratch_runs]) if scratch_runs else None,
               "pre_all": med([r["steps_to"]["0.9"] for r in pre]),
               "pre_target": med([r["target_steps_to"]["0.9"] for r in pre]),
               "scr_target": med([r["target_steps_to"]["0.9"] for r in scr]) if scr else None,
               "pre_steps": st.median(r["pre_steps"] for r in pre)}
        row["verdict"] = c2_verdict(row)
        rows.append(row)
    return rows


def c2_verdict(row: dict) -> str:
    """`only with` when the target is learned after its prerequisites but
    not alone; `helps` when the target phase is at most 0.8 of scratch and
    shorter than after scrambled prerequisites; `hurts` at 1.25 of scratch
    or more; `neither` when neither way learns it; else `neutral`."""
    s, p, x = row["scratch"], row["pre_target"], row["scr_target"]
    if not row["scratch_runs"]:
        return "no C1 yet"
    if p is None:
        return "neither" if s is None else "hurts"
    if s is None:
        return "only with"
    beats_control = x is None or p < x
    if p <= 0.8 * s and beats_control:
        return "helps"
    if p >= 1.25 * s:
        return "hurts"
    return "neutral"


VERDICTS = ("only with", "helps", "neutral", "hurts", "neither", "no C1 yet")


def c2_table(rows: list[dict]) -> list[str]:
    out = ["| target | level | prerequisites | alone (C1) | prerequisites first, all steps | "
           "target phase | target phase after scrambled | verdict |",
           "|---|---|---|---:|---:|---:|---:|---|"]
    for r in rows:
        out.append(f"| `{r['skill']}` | {r['level']} | {', '.join(r['needs'])} | "
                   f"{steps_text(r['scratch'], r['scratch_runs'])} | {steps_text(r['pre_all'], r['pre_runs'])} | "
                   f"{steps_text(r['pre_target'], r['pre_runs'])} | {steps_text(r['scr_target'], r['scr_runs'])} | "
                   f"{r['verdict']} |")
    return out


def c2_counts(rows: list[dict]) -> list[str]:
    out = ["| verdict | targets |", "|---|---:|"]
    for v in VERDICTS:
        out.append(f"| {v} | {sum(r['verdict'] == v for r in rows)} |")
    out.append(f"| all | {len(rows)} |")
    return out


# --------------------------------------------------------------- C3

SCHEDULE_COLOR = {"uniform": "#257de0", "gated": "#f47230", "graph": "#00b894", "progress": "#f2a600"}
SCHEDULE_LABEL = {"uniform": "uniform mix", "gated": "gated, with replay",
                  "graph": "prerequisite graph", "progress": "learning progress"}


def c3_groups(runs: list[dict]) -> dict[tuple[str, str], list[dict]]:
    g: dict = {}
    for r in runs:
        g.setdefault((r["model"], r["schedule"]), []).append(r)
    return g


def first_at(curve: list[dict], n: int) -> int | None:
    return next((row["step"] for row in curve if row.get("mastered", 0) >= n), None)


def c3_table(groups) -> list[str]:
    marks = (20, 40, 60)
    out = ["| model | schedule | seeds | skills passing at the end | passing on longer inputs | " +
           " | ".join(f"steps until {n} mastered" for n in marks) + " |",
           "|---|---|---:|---:|---:|" + "---:|" * len(marks)]
    for (model, sched), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], list(SCHEDULE_COLOR).index(kv[0][1]))):
        passed = [r["passed_final"] for r in rs]
        longer = [sum(v >= 0.9 for v in r["longer"].values()) for r in rs]
        cols = []
        for n in marks:
            at = [first_at(r["curve"], n) for r in rs]
            got = [x for x in at if x is not None]
            cols.append(f"{kilo(st.median(got))} ({len(got)}/{len(rs)})" if got else "never")
        out.append(f"| {model} | {SCHEDULE_LABEL[sched]} | {len(rs)} | {st.mean(passed):.1f} "
                   f"({min(passed)}–{max(passed)}) | {st.mean(longer):.1f} | " + " | ".join(cols) + " |")
    return out


def forgetting_table(runs: list[dict]) -> list[str]:
    """Per model, schedule and share kept for mastered skills: how many
    skills were mastered at some check, how many of those fail at the
    end, how many pass at the end, and when 60 were first mastered."""
    g: dict = {}
    for r in runs:
        g.setdefault((r["model"], r["schedule"], str(r.get("replay", "0.2"))), []).append(r)
    order = list(SCHEDULE_COLOR)
    out = ["| model | schedule | kept for mastered skills | seeds | mastered at some check | "
           "of those, failing at the end | passing at the end | steps until 60 mastered |",
           "|---|---|---|---:|---:|---:|---:|---:|"]
    for (model, sched, keep), rs in sorted(g.items(), key=lambda kv: (kv[0][0], order.index(kv[0][1]), kv[0][2])):
        mastered = [len(r["mastered_at"]) for r in rs]
        lost = [sum(r["final"][s] < 0.9 for s in r["mastered_at"]) for r in rs]
        passed = [r["passed_final"] for r in rs]
        at = [first_at(r["curve"], 60) for r in rs]
        got = [x for x in at if x is not None]
        keep_text = "all, evenly" if sched == "uniform" else ("each its 1/81" if keep == "auto" else f"{float(keep):.0%}")
        out.append(f"| {model} | {SCHEDULE_LABEL[sched]} | {keep_text} | {len(rs)} | {st.mean(mastered):.1f} | "
                   f"{st.mean(lost):.1f} | {st.mean(passed):.1f} ({min(passed)}–{max(passed)}) | "
                   f"{(kilo(st.median(got)) + f' ({len(got)}/{len(rs)})') if got else 'never'} |")
    return out


def passing_now(row: dict) -> int:
    """Skills at 90% or more at this check (a skill a schedule has not let
    in yet counts as failing)."""
    return sum(row.get(s, 0.0) >= 0.9 for s in SKILLS)


def mean_curve(rs: list[dict]) -> list[tuple[int, float]]:
    """Skills passing at each check, averaged over seeds at each eval step
    every seed reached."""
    per = [{row["step"]: passing_now(row) for row in r["curve"] if "mastered" in row} for r in rs]
    steps = sorted(set.intersection(*(set(p) for p in per))) if per else []
    return [(s, st.mean(p[s] for p in per)) for s in steps]


def svg_c3(groups) -> str:
    """Skills passing at each check against steps: one panel per model,
    one line per schedule, named at its end."""
    models = sorted({m for m, _ in groups})
    pw, ph, L, T, gap = 380, 250, 56, 70, 170
    W, H = L + len(models) * (pw + gap), T + ph + 60
    xmax = max((r["steps"] for rs in groups.values() for r in rs), default=1)
    ymax = len(SKILLS)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="system-ui, sans-serif" font-size="11">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         '<text x="16" y="24" font-size="15" font-weight="600" fill="#191919">'
         "One model for all 81 skills: how many pass as training goes on</text>",
         '<text x="16" y="42" fill="#666666">Skills at 90% held-out exact on 256 records at each check, mean '
         "over seeds; a schedule that moves data off mastered skills loses some of them.</text>"]
    for i, model in enumerate(models):
        x0 = L + i * (pw + gap)
        params = next((rs[0]["params"] for (m, _), rs in groups.items() if m == model), 0)
        o.append(f'<text x="{x0}" y="{T - 10}" font-weight="600" fill="#191919">{model} '
                 f'({params / 1e6:.1f}M parameters)</text>')
        for k in range(0, ymax + 1, 20):
            y = T + ph - ph * k / ymax
            o.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="#ececec"/>')
            o.append(f'<text x="{x0 - 6}" y="{y + 4:.1f}" text-anchor="end" fill="#666666">{k}</text>')
        for k in range(0, int(xmax) + 1, 10_000):
            x = x0 + pw * k / xmax
            o.append(f'<text x="{x:.1f}" y="{T + ph + 16}" text-anchor="middle" fill="#666666">{k // 1000}k</text>')
        o.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{T + ph}" y2="{T + ph}" stroke="#999999"/>')
        o.append(f'<text x="{x0 + pw / 2}" y="{T + ph + 34}" text-anchor="middle" fill="#666666">steps</text>')
        ends = []
        for sched, color in SCHEDULE_COLOR.items():
            rs = groups.get((model, sched))
            if not rs:
                continue
            pts = mean_curve(rs)
            if not pts:
                continue
            path = " ".join(f"{x0 + pw * s / xmax:.1f},{T + ph - ph * v / ymax:.1f}" for s, v in pts)
            o.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" '
                     f'stroke-linejoin="round"><title>{SCHEDULE_LABEL[sched]}: {pts[-1][1]:.0f} skills '
                     f'passing at {kilo(pts[-1][0])} steps</title></polyline>')
            ends.append([T + ph - ph * pts[-1][1] / ymax, sched, pts[-1][1], color])
        ends.sort()
        for j in range(1, len(ends)):          # keep end labels 13px apart
            ends[j][0] = max(ends[j][0], ends[j - 1][0] + 13)
        for y, sched, v, color in ends:
            o.append(f'<circle cx="{x0 + pw + 8}" cy="{y - 4:.1f}" r="4" fill="{color}"/>')
            o.append(f'<text x="{x0 + pw + 16}" y="{y:.1f}" fill="#191919">{SCHEDULE_LABEL[sched]} '
                     f'({v:.0f})</text>')
    o.append(f'<text x="{L - 40}" y="{T + ph / 2}" fill="#666666" transform="rotate(-90 {L - 40} {T + ph / 2})" '
             f'text-anchor="middle">skills passing</text>')
    o.append("</svg>")
    return "\n".join(o)


# --------------------------------------------------------------- the graph

VERDICT_EDGE = {"helps": ("#257de0", "2"), "only with": ("#257de0", "2"),
                "neutral": ("#c9c9c9", "1.2"), "hurts": ("#f47230", "1.6"),
                "neither": ("#9a9a9a", "1.2")}
HOW_FILL = {"one pass": "#dbe9fb", "with steps": "#cdf1e8", "not learned": "#eeeeee"}
HOW_EDGE = {"one pass": "#257de0", "with steps": "#00a888", "not learned": "#9a9a9a"}


def how_learned(c1: dict) -> dict[str, str]:
    """`one pass` when C1's one-prompt arm passes; `with steps` when the
    written steps, a decidable prompt or a wider generator teach it."""
    steps = {}
    for tag in ("c1trace", "c1trace2", "c1wide", "c1wide2"):
        for (s, _), rs in c1_cells(load(tag, "c1")).items():
            steps[s] = steps.get(s, False) or passes(rs)
    out = {}
    for s in SKILLS:
        if passes(c1.get((s, "canonical"), [])):
            out[s] = "one pass"
        elif steps.get(s):
            out[s] = "with steps"
        else:
            out[s] = "not learned"
    return out


def svg_graph(c1: dict, rows: list[dict]) -> str:
    """The prerequisite graph, laid out by depth: each skill is a box,
    filled by how it is learned; each edge into a skill is drawn by what
    training its prerequisites first did to it (C2)."""
    needs = {s: [p for p in P.CASES[s][2] if p in SKILLS] for s in SKILLS}
    depth: dict[str, int] = {}

    def d(s: str) -> int:
        if s not in depth:
            depth[s] = 0 if not needs[s] else 1 + max(d(p) for p in needs[s])
        return depth[s]

    cols: dict[int, list[str]] = {}
    for s in SKILLS:
        cols.setdefault(d(s), []).append(s)
    pos: dict[str, float] = {}
    for k in sorted(cols):            # order each column by its prerequisites' places
        cols[k].sort(key=lambda s: (sum(pos[p] for p in needs[s]) / len(needs[s]) if needs[s] else SKILLS.index(s)))
        for i, s in enumerate(cols[k]):
            pos[s] = i
    for _ in range(4):                # and by its dependants', back and forth
        for k in sorted(cols, reverse=True):
            dep = {s: [t for t in SKILLS if s in needs[t]] for s in cols[k]}
            cols[k].sort(key=lambda s: (sum(pos[t] for t in dep[s]) / len(dep[s]) if dep[s] else pos[s]))
            for i, s in enumerate(cols[k]):
                pos[s] = i
        for k in sorted(cols):
            cols[k].sort(key=lambda s: (sum(pos[p] for p in needs[s]) / len(needs[s]) if needs[s] else pos[s]))
            for i, s in enumerate(cols[k]):
                pos[s] = i
    verdict = {r["skill"]: r["verdict"] for r in rows}
    how = how_learned(c1)
    cw, rh, bw, bh, L, T = 158, 30, 132, 20, 20, 118
    tallest = max(len(v) for v in cols.values())
    W, H = L + cw * len(cols) + 10, T + rh * tallest + 30

    def xy(s: str) -> tuple[float, float]:
        k = d(s)
        off = (tallest - len(cols[k])) * rh / 2
        return L + k * cw, T + off + pos[s] * rh

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="system-ui, sans-serif" font-size="10.5">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         '<text x="20" y="26" font-size="15" font-weight="600" fill="#191919">'
         "81 skills and what their prerequisites did, measured</text>",
         '<text x="20" y="44" fill="#666666">Columns: steps from a root skill. A box is a skill, filled by how a '
         "0.8M model learns it alone; an arrow is a prerequisite of the hand-drawn graph, drawn by what training "
         "the prerequisites first did to the target (C2, 3 seeds, against scrambled prerequisites).</text>"]
    lx = 20
    for label, (color, width) in (("prerequisites first: faster than alone and than scrambled", VERDICT_EDGE["helps"]),
                                  ("no clear effect", VERDICT_EDGE["neutral"]),
                                  ("slower than alone", VERDICT_EDGE["hurts"]),
                                  ("target learned neither way", VERDICT_EDGE["neither"])):
        dash = ' stroke-dasharray="3 3"' if label.startswith("target") else ""
        o.append(f'<line x1="{lx}" x2="{lx + 22}" y1="68" y2="68" stroke="{color}" stroke-width="{width}"{dash}/>')
        o.append(f'<text x="{lx + 28}" y="72" fill="#191919">{label}</text>')
        lx += 28 + 7 * len(label) + 24
    lx = 20
    for label in ("one pass", "with steps", "not learned"):
        o.append(f'<rect x="{lx}" y="84" width="22" height="13" rx="3" fill="{HOW_FILL[label]}" '
                 f'stroke="{HOW_EDGE[label]}"/>')
        text = {"one pass": "learned in one pass", "with steps": "learned with written steps (or a decidable "
                "prompt, a wider generator)", "not learned": "not learned in 10,000 steps"}[label]
        o.append(f'<text x="{lx + 28}" y="95" fill="#191919">{text}</text>')
        lx += 28 + 6.3 * len(text) + 24
    for t in SKILLS:                  # edges under the boxes
        color, width = VERDICT_EDGE.get(verdict.get(t, "neutral"), VERDICT_EDGE["neutral"])
        dash = ' stroke-dasharray="3 3"' if verdict.get(t) == "neither" else ""
        x2, y2 = xy(t)
        for p in needs[t]:
            x1, y1 = xy(p)
            a, b = x1 + bw, y1 + bh / 2
            c, e = x2, y2 + bh / 2
            mid = (a + c) / 2
            o.append(f'<path d="M{a:.0f},{b:.0f} C{mid:.0f},{b:.0f} {mid:.0f},{e:.0f} {c:.0f},{e:.0f}" fill="none" '
                     f'stroke="{color}" stroke-width="{width}" opacity="0.85"{dash}>'
                     f'<title>{p} → {t}: {verdict.get(t, "not measured")}</title></path>')
    for s in SKILLS:
        x, y = xy(s)
        h = how[s]
        o.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="4" fill="{HOW_FILL[h]}" '
                 f'stroke="{HOW_EDGE[h]}"><title>{s} ({P.CASES[s][0]}): {h}; prerequisites first: '
                 f'{verdict.get(s, "no prerequisites")}</title></rect>')
        o.append(f'<text x="{x + 6}" y="{y + 14}" fill="#191919">{s}</text>')
    o.append("</svg>")
    return "\n".join(o)


# --------------------------------------------------------------- S1: sizes

RAMP = ("#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e")


def s1_groups(runs: list[dict]) -> dict:
    g: dict = {}
    for r in runs:
        c = r["config"]
        g.setdefault((c["layers"], c["dim"], c["tok"]), []).append(r)
    return g


def s1_cell(rs: list[dict]) -> tuple[int, int, float | None]:
    got = [r["steps_to"]["0.9"] for r in rs if r["steps_to"]["0.9"] is not None]
    return len(got), len(rs), (st.median(got) if got else None)


def s1_table(g: dict) -> list[str]:
    from experiments.catalogue.sizes import DEPTHS, WIDTHS
    out = ["| layers \\ width | " + " | ".join(str(w) for w in WIDTHS) + " |",
           "|---|" + "---|" * len(WIDTHS)]
    for layers in DEPTHS:
        cells = []
        for dim in WIDTHS:
            rs = g.get((layers, dim, "bytes"), [])
            if not rs:
                cells.append("")
                continue
            n, total, med = s1_cell(rs)
            cells.append(f"{n}/{total}, {kilo(med) if med else '-'}, {rs[0]['params'] / 1e6:.2f}M")
        out.append(f"| {layers} | " + " | ".join(cells) + " |")
    return out


def tok_table(g: dict) -> list[str]:
    from experiments.catalogue.sizes import TOK_SIZES
    out = ["| model | tokens | skills learned | median steps | not learned |", "|---|---|---:|---:|---|"]
    for layers, dim in TOK_SIZES:
        for tok in ("bytes", "bpe", "bpe-digits"):
            rs = g.get((layers, dim, tok), [])
            if not rs:
                continue
            n, total, med = s1_cell(rs)
            miss = sorted(r["skill"] for r in rs if r["steps_to"]["0.9"] is None)
            out.append(f"| {layers} layers x {dim} | {tok} | {n}/{total} | {kilo(med) if med else '-'} | "
                       f"{', '.join(f'`{m}`' for m in miss)} |")
    return out


def svg_sizes(g: dict) -> str:
    """Skills learned of the panel at each depth and width (bytes): darker
    is more; each cell also gives the median steps and the parameters."""
    from experiments.catalogue.sizes import DEPTHS, WIDTHS, PANEL
    cw, ch, L, T = 150, 64, 90, 96
    W, H = L + cw * len(WIDTHS) + 20, T + ch * len(DEPTHS) + 56
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="system-ui, sans-serif" font-size="11">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         '<text x="16" y="24" font-size="15" font-weight="600" fill="#191919">'
         f"How small can the model be? Skills learned of {len(PANEL)}, by depth and width</text>",
         '<text x="16" y="42" fill="#666666">Each skill alone, fresh records, up to 10,000 steps, one seed; the '
         "multi-step skills with their written steps. Cell: skills at 90% held-out exact, median steps,</text>",
         '<text x="16" y="57" fill="#666666">parameters. Byte tokens. Darkest: every skill learned; next: all but '
         "one or two.</text>"]
    for j, dim in enumerate(WIDTHS):
        o.append(f'<text x="{L + cw * j + cw / 2}" y="{T - 10}" text-anchor="middle" fill="#191919" '
                 f'font-weight="600">width {dim}</text>')
    for i, layers in enumerate(DEPTHS):
        y = T + ch * i
        o.append(f'<text x="{L - 10}" y="{y + ch / 2 + 4}" text-anchor="end" fill="#191919" '
                 f'font-weight="600">{layers} layer{"s" if layers > 1 else ""}</text>')
        for j, dim in enumerate(WIDTHS):
            rs = g.get((layers, dim, "bytes"), [])
            if not rs:
                continue
            n, total, med = s1_cell(rs)
            k = 6 if n == total else 5 if n >= total - 2 else 4 if n >= 20 else 3 if n >= 15 else 2 if n >= 10 else 1
            ink = "#ffffff" if k >= 4 else "#191919"
            x = L + cw * j
            o.append(f'<rect x="{x + 2}" y="{y + 2}" width="{cw - 4}" height="{ch - 4}" rx="4" fill="{RAMP[k]}">'
                     f'<title>{layers} layers x {dim}: {n}/{total} learned, median {med} steps, '
                     f'{rs[0]["params"]:,} parameters</title></rect>')
            o.append(f'<text x="{x + cw / 2}" y="{y + 26}" text-anchor="middle" fill="{ink}" font-size="15" '
                     f'font-weight="600">{n}/{total}</text>')
            o.append(f'<text x="{x + cw / 2}" y="{y + 44}" text-anchor="middle" fill="{ink}">'
                     f'{kilo(med) if med else "-"} steps, {rs[0]["params"] / 1e6:.2f}M</text>')
    o.append(f'<text x="16" y="{H - 16}" fill="#666666">Depth matters more than width: one layer never learns '
             "them all; two layers of width 128 or four of width 64 do.</text>")
    o.append("</svg>")
    return "\n".join(o)


# --------------------------------------------------------------- S2: limits

OP_SIGN = {"add": "+", "sub": "−", "div": "//", "mod": "%"}
SIZES = ("small", "medium", "long", "extrapolate")


def s2_ops(runs: list[dict]) -> dict:
    return {(r["op"], r["n"], r["m"]): r for r in runs if r.get("part") == "ops"}


def ops_table(ops: dict) -> list[str]:
    out = ["| a digits | b digits | " + " | ".join(f"a{OP_SIGN[o]}b" for o in OP_SIGN) + " |",
           "|---:|---:|" + "---|" * len(OP_SIGN)]
    for n in range(1, 7):
        for m in range(1, n + 1):
            cells = []
            for op in OP_SIGN:
                r = ops.get((op, n, m))
                if not r:
                    cells.append("")
                else:
                    s = r["steps_to"]["0.9"]
                    cells.append(kilo(s) if s else f"best {r['best']:.0%}")
            out.append(f"| {n} | {m} | " + " | ".join(cells) + " |")
    return out


def svg_ops(ops: dict) -> str:
    """One panel per operation: a's digits down, b's across; blue where one
    pass reaches 90% (darker is faster), orange with the best accuracy where
    it does not."""
    cw, ch, gap, L, T = 46, 30, 40, 40, 92
    pw = cw * 6
    W, H = L + 4 * (pw + gap), T + ch * 6 + 60
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="system-ui, sans-serif" font-size="11">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         '<text x="16" y="24" font-size="15" font-weight="600" fill="#191919">'
         "What one pass computes: the answer alone, by the digits of a (rows) and b (columns)</text>",
         '<text x="16" y="42" fill="#666666">4 layers x 128, fresh records, up to 10,000 steps, one seed. Blue: '
         "steps to 90% held-out exact (darker is faster); orange: the best accuracy where 90% is not reached.</text>"]
    for k, op in enumerate(OP_SIGN):
        x0 = L + k * (pw + gap)
        o.append(f'<text x="{x0 + pw / 2}" y="{T - 22}" text-anchor="middle" font-size="13" font-weight="600" '
                 f'fill="#191919">a {OP_SIGN[op]} b</text>')
        for m in range(1, 7):
            o.append(f'<text x="{x0 + cw * (m - 1) + cw / 2}" y="{T - 6}" text-anchor="middle" fill="#666666">{m}</text>')
        for n in range(1, 7):
            o.append(f'<text x="{x0 - 8}" y="{T + ch * (n - 1) + ch / 2 + 4}" text-anchor="end" fill="#666666">{n}</text>')
            for m in range(1, n + 1):
                r = ops.get((op, n, m))
                if not r:
                    continue
                s = r["steps_to"]["0.9"]
                if s:
                    fill = RAMP[6] if s <= 500 else RAMP[5] if s <= 1000 else RAMP[4] if s <= 2500 else RAMP[3]
                    ink, label = ("#ffffff" if s <= 2500 else "#191919"), kilo(s)
                else:
                    fill, ink, label = "#fbe3d6", "#191919", f"{r['best']:.0%}"
                x, y = x0 + cw * (m - 1), T + ch * (n - 1)
                o.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="3" fill="{fill}">'
                         f'<title>{n}-digit {OP_SIGN[op]} {m}-digit: {label}</title></rect>')
                o.append(f'<text x="{x + cw / 2}" y="{y + ch / 2 + 4}" text-anchor="middle" fill="{ink}">{label}</text>')
    o.append(f'<text x="16" y="{H - 16}" fill="#666666">Sums and differences are computed in one pass to six '
             "digits; a quotient or remainder only when the quotient has one digit, or the divisor does.</text>")
    o.append("</svg>")
    return "\n".join(o)


def scale_table(runs: list[dict]) -> list[str]:
    g: dict = {}
    for r in runs:
        sc = r.get("config", {}).get("scale")
        if sc and r.get("exp") != "s2":
            g.setdefault((r["skill"], r["arm"]), {})[sc] = r
    out = ["| skill | form | " + " | ".join(SIZES) + " |", "|---|---|" + "---|" * len(SIZES)]
    for (skill, arm), d in sorted(g.items(), key=lambda kv: (SKILLS.index(kv[0][0]), kv[0][1])):
        cells = []
        for sc in SIZES:
            r = d.get(sc)
            s = r["steps_to"]["0.9"] if r else None
            cells.append("" if not r else kilo(s) if s else f"best {r['best']:.0%}")
        out.append(f"| `{skill}` | {'one pass' if arm == 'canonical' else 'with steps'} | " + " | ".join(cells) + " |")
    return out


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
    fix = c1_cells(load("c1fix", "c1fix"))
    if fix:
        md += ["## The pilot's surface with the format choice made decidable", "",
               "`surface_fixed`: as `surface`, but a record whose answer thinks in `<think>` says so in "
               "its system line (F12).", "",
               "| skill | one English prompt | 4 languages, 6 headers | the same, decidable |",
               "|---|---|---|---|"]
        for s in sorted({s for s, _ in fix}):
            out = [cell_text(c1.get((s, a), [])) for a in ("canonical", "surface")]
            md.append(f"| `{s}` | {out[0]} | {out[1]} | {cell_text(fix[(s, 'surface_fixed')])} |")
        md.append("")
    c2 = c2_rows(c1, load("c2", "c2"))
    if c2:
        md += ["## C2: prerequisites first", "",
               "Median steps to 90% over 3 seeds, a seed that never got there counted at the 10,000-step "
               "budget; `>10k` when fewer than 2 seeds got there. *All steps* counts the prerequisite "
               "phase too (the compute view); *target phase* starts when the prerequisites pass 95% or "
               "at 5,000 steps (the transfer view). The control trains the same number of steps on the "
               "prerequisites with scrambled answers.", ""]
        md += c2_counts(c2) + [""] + c2_table(c2) + [""]
        (IMG / "dependency_graph.svg").write_text(svg_graph(c1, c2), encoding="utf-8")
    s1 = s1_groups(load("sizes", "s1"))
    if s1:
        md += ["## S1: how small can the model be, and what does the tokenizer cost?", "",
               "A 26-skill panel, each skill alone (multi-step ones with their written steps), one seed. "
               "Cell: skills at 90% held-out exact within 10,000 steps, median steps of those, parameters.", ""]
        md += s1_table(s1) + [""] + tok_table(s1) + [""]
        (IMG / "sizes.svg").write_text(svg_sizes(s1), encoding="utf-8")
    limits = load("limits", "s2")
    if limits:
        ops = s2_ops(limits)
        md += ["## S2: what one pass computes, by size", "",
               "The answer alone, by the digits of each operand (4 layers x 128, one seed): steps to 90% "
               "held-out exact, or the best accuracy.", ""]
        md += ops_table(ops) + [""]
        md += ["Every catalogue skill whose generator takes a size, trained and tested at one size at a time:",
               ""] + scale_table(limits) + [""]
        (IMG / "one_pass_ops.svg").write_text(svg_ops(ops), encoding="utf-8")
    c3 = c3_groups(load("c3", "c3"))
    if c3:
        md += ["## C3: one model for all skills", "",
               "Skills passing 90% on 512 held-out records at the end of 40,000 steps (mean and range "
               "over seeds), and the steps until a number of skills were first mastered (seeds that "
               "got there).", ""]
        md += c3_table(c3) + [""]
        (IMG / "c3_curves.svg").write_text(svg_c3(c3), encoding="utf-8")
        md += ["What a schedule keeps: skills mastered at some check (256 records) and, of those, the "
               "ones below 90% on 512 records at the end. C3b varies the share of each batch kept "
               "for the mastered skills.", ""]
        md += forgetting_table(load("c3", "c3") + load("c3b", "c3")) + [""]
    (RES / "summary.md").parent.mkdir(exist_ok=True)
    (RES / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
