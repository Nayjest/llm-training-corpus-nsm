"""Audit of experiment v1 conditions: what was actually measured, and
where the measurement itself was flawed.

    python -m experiments.symbolic_foundations.audit

Checks, each printed and saved to results/audit.json:
1. Validator on a fresh seed range (answers recompute from text).
2. Train/test overlap for finite cases (same canonical expression in
   both splits) — v1 enforced held-out combinations only for
   mul_table/div; every finite case is checked here.
3. Untrained-model floors: exact and answer-token accuracy of a random
   initialisation, so token accuracies in REPORT.md can be read against
   the free baseline (separators and EOS are predictable tokens).
4. Determinism: same seed -> same record; split changes the draw.
5. Budget accounting of the v1 matrix (steps actually trained per
   condition, read back from results/matrix.json configs/logs).

Verify: VERIFY.md step 3. Findings: REPORT.md section 9.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from experiments.symbolic_foundations.cases import CASES, make_record, verify
from experiments.symbolic_foundations.train_tiny import TinyGPT, evaluate_exact, make_recs

HERE = Path(__file__).resolve().parent
FINITE = ("add_small", "sub_small", "mul_table", "div_floor", "div_mod",
          "powers_small", "gcd_small", "is_prime", "compare_vals")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    out: dict = {}

    bad = total = 0
    for case in CASES:
        for seed in range(5000, 5025):
            for lang in ("en", "uk"):
                for header in ("md", "chat"):
                    rec = make_record(case, lang, header, seed, "test" if seed % 2 else "train")
                    total += 1
                    bad += 0 if verify(rec) else 1
    out["validator_fresh_seeds"] = {"total": total, "failed": bad}
    print("validator:", out["validator_fresh_seeds"])

    overlap = {}
    for case in FINITE:
        train_exprs = {make_record(case, "en", "md", s, "train").payload.get("expr")
                       for s in range(400)}
        train_exprs.discard(None)
        test_exprs = [make_record(case, "en", "md", s, "test").payload.get("expr")
                      for s in range(400)]
        test_exprs = [e for e in test_exprs if e]
        overlap[case] = {"test_n": len(test_exprs),
                         "test_in_train": sum(e in train_exprs for e in test_exprs),
                         "train_universe": len(train_exprs)}
    out["finite_overlap"] = overlap
    for c, v in overlap.items():
        print(f"overlap {c}: {v['test_in_train']}/{v['test_n']} test exprs also in train sample")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = TinyGPT().to(device)
    recs = make_recs(list(CASES), 24, 978, "test")
    acc = evaluate_exact(model, recs, device, per_case=12)
    floors = {"exact_mean": round(sum(v["accuracy"] for v in acc.values()) / len(acc), 3),
              "token_mean": round(sum(v["token_accuracy"] for v in acc.values()) / len(acc), 3)}
    out["untrained_floor"] = floors
    print("untrained floor:", floors)

    a = make_record("mul_table", "en", "md", 42, "train")
    b = make_record("mul_table", "en", "md", 42, "train")
    c = make_record("mul_table", "en", "md", 42, "test")
    out["determinism"] = {"same_seed_same_text": a.text() == b.text(),
                          "split_changes_draw": a.text() != c.text()}
    print("determinism:", out["determinism"])

    matrix = json.loads((HERE / "results" / "matrix.json").read_text(encoding="utf-8"))
    budgets = {}
    for name, run in matrix.items():
        cfg = run["config"]
        budgets[name] = cfg["steps_per_level"] * 5 if name == "staged" else cfg["steps"]
    out["v1_step_budgets"] = budgets
    print("v1 budgets:", budgets)

    path = HERE / "results" / "audit.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
