"""The ablation matrix: does a prerequisite case make its dependent case
learn faster, and does staging by level beat shuffling?

    python -m experiments.symbolic_foundations.run_matrix            # all conditions
    python -m experiments.symbolic_foundations.run_matrix --only shuffled_all,staged

Conditions (equal step budgets unless staged, where each level gets the
same steps the shuffled run gets in total divided by levels):
- shuffled_all: every case mixed from the start (control).
- staged: levels added L0 -> L4 cumulatively (the curriculum).
- drop_L0: no L0 case at all; L1-L4 shuffled. If L0 grounding matters,
  dependent cases should lag the control at equal steps.
- drop_copy: no copy/mirror/reverse family (the rest of L0 stays).
- mul_direct / mul_scratch: L0-L2 plus one multiplication format for
  large products; the direct-vs-scratchpad question, format-matched.

Every condition is evaluated on the same held-out test records (fresh
seeds, held-out combinations for finite cases, longer scales included),
so differences are in the training, not the test.

Data: DATA.md section 7. Verify: VERIFY.md step 7. Results: REPORT.md section 4.
"""

from __future__ import annotations

import argparse
import json
import sys
from types import SimpleNamespace

from experiments.symbolic_foundations.cases import CASES
from experiments.symbolic_foundations.train_tiny import LEVEL_ORDER, run


def base_args(name: str, **over):
    d = dict(name=name, mode="shuffled", seed=0, steps=900, steps_per_level=300,
             n_per_case=160, eval_per_case=12, loss="answer", lr=2e-3, batch=64,
             dim=128, layers=4, heads=4, levels=",".join(LEVEL_ORDER),
             drop="", only=None, out=None)
    d.update(over)
    return SimpleNamespace(**d)


def conditions(steps: int, steps_per_level: int):
    l0 = [c for c, (lvl, _i, _p) in CASES.items() if lvl == "L0"]
    copy_family = [c for c in CASES if c.startswith("copy_")] + ["mirror_digits", "reverse_seq"]
    upto_l2 = [c for c, (lvl, _i, _p) in CASES.items() if lvl in ("L0", "L1", "L2")]
    return {
        "shuffled_all": base_args("shuffled_all", steps=steps,
                                  steps_per_level=steps_per_level),
        "staged": base_args("staged", mode="staged", steps=steps,
                            steps_per_level=steps_per_level),
        "drop_L0": base_args("drop_L0", steps=steps, steps_per_level=steps_per_level,
                             drop=",".join(l0)),
        "drop_copy": base_args("drop_copy", steps=steps, steps_per_level=steps_per_level,
                               drop=",".join(copy_family)),
        "mul_direct": base_args("mul_direct", steps=steps * 2 // 3,
                                steps_per_level=steps_per_level,
                                only=",".join(upto_l2 + ["mul_large"])),
        "mul_scratch": base_args("mul_scratch", steps=steps * 2 // 3,
                                 steps_per_level=steps_per_level,
                                 only=",".join(upto_l2 + ["mul_large_scratch"])),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", help="comma list of conditions")
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--steps-per-level", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="experiments/symbolic_foundations/results/matrix.json")
    a = ap.parse_args()
    conds = conditions(a.steps, a.steps_per_level)
    if a.only:
        conds = {k: v for k, v in conds.items() if k in a.only.split(",")}
    results = {}
    for name, args in conds.items():
        args.seed = a.seed
        args.out = f"experiments/symbolic_foundations/results/{name}.json"
        print(f"== {name} ==", flush=True)
        results[name] = run(args)
        print(f"   mean exact {results[name]['final'].get('mean')}  "
              f"token {results[name]['final'].get('mean_token')}  "
              f"by level (token) {results[name]['final'].get('by_level_token')}", flush=True)
    from pathlib import Path
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({k: {"final": v["final"], "seconds": v["seconds"],
                                    "parameters": v["parameters"], "config": v["config"]}
                               for k, v in results.items()}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
