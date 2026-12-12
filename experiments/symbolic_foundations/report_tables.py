"""Generate REPORT.md's complete trainability table and per-hypothesis
check results from the raw JSON logs.

    python -m experiments.symbolic_foundations.report_tables

Updates two marker-delimited sections of REPORT.md (§13):
- trainability: every case × both sizes (best content accuracy,
  optimal repetitions, verdict), size-needed summary, and a link to
  the case's CATALOGUE.md card;
- hypotheses: every prerequisite edge group with the checks actually
  run — v1 drop ablations (final token accuracy, joint training),
  v2 learn-speed AUCs, v3 gated AUC — and the unchecked edges with
  their screen baselines. Numbers are recomputed from
  results/learnable.json, matrix.json, learnspeed.json and
  learnspeed_gated_nth.json, never hand-typed.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

from experiments.symbolic_foundations.cases import CASES, DESCRIBE

HERE = Path(__file__).resolve().parent


def slug(heading: str) -> str:
    # GitHub's slugger: drop punctuation (incl. the em dash), then every
    # remaining space becomes a hyphen — collapsing runs breaks anchors.
    return re.sub(r"[^\w\s-]", "", heading.lower()).strip().replace(" ", "-")


def catalogue_link(case: str) -> str:
    anchor = slug(f"{case} — {DESCRIBE[case]}")
    return f"[card](CATALOGUE.md#{anchor})"


def trainability_table(runs: dict) -> str:
    lines = ["| case | level | dataset | curve | S best | S opt-rep | S verdict | "
             "L best | L opt-rep | L verdict | size needed |",
             "|---|---|---|---|---:|---:|---|---:|---:|---|---|"]
    for case, (level, _i, _p) in CASES.items():
        s, l = runs.get((case, "S")), runs.get((case, "L"))

        def fmt(r):
            return ("pending", "—", "pending") if r is None else (
                f"{r['best_test_content']:.2f}", f"{r['optimal_repetitions']:.0f}",
                r["verdict"])

        sb, so, sv = fmt(s)
        lb, lo, lv = fmt(l)
        if s and s["verdict"] == "learnable":
            needed = "S"
        elif l and l["verdict"] == "learnable":
            needed = "L only"
        elif s is None or l is None:
            needed = "pending"
        else:
            needed = "neither"
        lines.append(f"| `{case}` | {level} | {catalogue_link(case)} | "
                     f"[curve](img/curves/{case}.svg) | {sb} | {so} | {sv} | "
                     f"{lb} | {lo} | {lv} | {needed} |")
    return "\n".join(lines)


def _auc(runs, target, arm, scale="small"):
    vals = []
    for r in runs:
        if r["target"] == target and r["arm"] == arm:
            vals.append(statistics.mean(
                c["eval"][scale]["content"] for c in r["curve"]))
    return round(statistics.mean(vals), 3) if vals else None


def hypotheses_section(learnable_runs: dict) -> str:
    out = ["#### Checked: v1 drop ablations (joint training, final token accuracy)", "",
           "Dropping the prerequisite family from the shuffled mixture; "
           "Δ = dropped − shuffled token accuracy (matrix.json). "
           "Negative Δ = prerequisite was helping under joint training.", "",
           "| target ← prereqs | shuffled | drop_L0 Δ | drop_copy Δ |",
           "|---|---:|---:|---:|"]
    matrix = json.loads((HERE / "results" / "matrix.json").read_text(encoding="utf-8"))

    def tok(cond, case):
        return matrix[cond]["final"]["by_case"].get(case, {}).get("token_accuracy")

    checked = set()
    for case, (_lvl, _i, prereq) in CASES.items():
        if not prereq or case not in matrix["shuffled_all"]["final"]["by_case"]:
            continue
        base = tok("shuffled_all", case)
        d0, dc = tok("drop_L0", case), tok("drop_copy", case)
        if base is None or (d0 is None and dc is None):
            continue
        checked.add(case)
        out.append(f"| `{case}` ← {', '.join(prereq)} | {base:.2f} | "
                   f"{('—' if d0 is None else f'{d0-base:+.2f}')} | "
                   f"{('—' if dc is None else f'{dc-base:+.2f}')} |")
    out += ["", "#### Checked: v2 learn-speed (pretrain 150 → target curve AUC, small content)", "",
            "| target | none | semantic | scrambled | semantic−scrambled |",
            "|---|---:|---:|---:|---:|"]
    ls = json.loads((HERE / "results" / "learnspeed.json").read_text(encoding="utf-8"))["runs"]
    for target in sorted({r["target"] for r in ls}):
        a_none, a_sem, a_scr = (_auc(ls, target, a) for a in ("none", "semantic", "scrambled"))
        if None not in (a_none, a_sem, a_scr):
            out.append(f"| `{target}` | {a_none:.3f} | {a_sem:.3f} | {a_scr:.3f} | "
                       f"{a_sem-a_scr:+.3f} |")
            checked.add(target)
    gated = json.loads((HERE / "results" / "learnspeed_gated_nth.json").read_text(encoding="utf-8"))
    summ = gated.get("summary", {})
    if summ:
        out += ["", "#### Checked: v3 gated pretrain (nth_symbol, AUC small content)", "",
                "| arm | AUC | pretrain steps |", "|---|---:|---:|"]
        for arm in ("none", "gated", "matched"):
            if arm in summ:
                out.append(f"| {arm} | {summ[arm]['small_content_auc']:.3f} | "
                           f"{summ[arm]['pre_steps']} |")
        checked.add("nth_symbol")
    out += ["", "#### Not yet checked (screen baseline only)", "",
            "Target ← prerequisites, with single-case screen verdicts (S/L) "
            "from the trainability table above. First check for each is "
            "the §12.1 paired dose-response once P0 fixes land.", ""]
    for case, (_lvl, _i, prereq) in CASES.items():
        if not prereq or case in checked:
            continue
        s = learnable_runs.get((case, "S"))
        l = learnable_runs.get((case, "L"))
        sv = s["verdict"] if s else "pending"
        lv = l["verdict"] if l else "pending"
        out.append(f"- `{case}` ← {', '.join(prereq)} — screen S: {sv}, L: {lv}")
    return "\n".join(out)


def replace_between(text: str, start: str, end: str, body: str) -> str:
    head, rest = text.split(start, 1)
    _old, tail = rest.split(end, 1)
    return f"{head}{start}\n{body}\n{end}{tail}"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    data = json.loads((HERE / "results" / "learnable.json").read_text(encoding="utf-8"))
    runs = {(r["case"], r["size"]): r for r in data["runs"]}
    path = HERE / "REPORT.md"
    text = path.read_text(encoding="utf-8")
    text = replace_between(text, "<!-- trainability:start -->", "<!-- trainability:end -->",
                           trainability_table(runs))
    text = replace_between(text, "<!-- hypotheses:start -->", "<!-- hypotheses:end -->",
                           hypotheses_section(runs))
    path.write_text(text, encoding="utf-8")
    print(f"REPORT tables regenerated ({len(runs)} screen runs)")


if __name__ == "__main__":
    main()
