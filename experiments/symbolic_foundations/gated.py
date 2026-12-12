"""Gated-pretrain test for one target (v3): the prerequisite hypothesis
in its strong form — pretrain until the prerequisite itself is mastered
(held-out content accuracy criterion), then measure target learning
speed against a scrambled pretrain of exactly the same step count.

    python -m experiments.symbolic_foundations.gated

Target: nth_symbol. Prerequisites: copy_spaced + count_up. Arms per seed:
- none:      target only.
- gated:     semantic pretrain in 50-step chunks until prerequisite test
             content accuracy >= criterion (cap), then target.
- matched:   scrambled-answer pretrain for exactly the steps `gated`
             needed on this seed, then target.
Pretrain and target use separate RNG streams seeded identically across
arms, so the target training data sequence is the same for every arm.

Data: DATA.md section 7. Verify: VERIFY.md step 9. Results: REPORT.md section 9 (v3).
"""

from __future__ import annotations

import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

from experiments.symbolic_foundations.cases import make_record
from experiments.symbolic_foundations.learnspeed import evaluate, free_exact, train_steps

HERE = Path(__file__).resolve().parent
TARGET = "nth_symbol"
PREREQ = ["copy_spaced", "count_up"]


def prereq_test():
    recs = []
    for case in PREREQ:
        recs += [make_record(case, "en", "md" if i % 2 else "chat",
                             700_000 + i * 13, "test", scale="small") for i in range(24)]
    return {"small": recs}


def run_seed(seed, device, criterion=0.7, cap=1000, target_steps=400, check=50):
    sets_pre = prereq_test()
    results = {}
    gated_steps = None
    for arm in ("gated", "matched", "none"):
        torch.manual_seed(seed)
        from experiments.symbolic_foundations.train_tiny import TinyGPT
        model = TinyGPT().to(device)
        rng_pre = random.Random(50_000 + seed)
        rng_tgt = random.Random(60_000 + seed)
        pre_done = 0
        if arm == "gated":
            opt = sched = None
            while pre_done < cap:
                _, opt, sched = train_steps(model, PREREQ, check, rng_pre, device,
                                            opt=opt, sched=sched, total_for_schedule=cap)
                pre_done += check
                acc = evaluate(model, sets_pre, device)["small"]["content"]
                if acc >= criterion:
                    break
            gated_steps = pre_done
        elif arm == "matched":
            train_steps(model, PREREQ, gated_steps, rng_pre, device, scrambled=True)
            pre_done = gated_steps
        from experiments.symbolic_foundations.learnspeed import test_set
        sets = test_set(TARGET)
        curve = []
        opt = sched = None
        t0 = time.perf_counter()
        done = 0
        while done < target_steps:
            _, opt, sched = train_steps(model, [TARGET], check, rng_tgt, device,
                                        opt=opt, sched=sched,
                                        total_for_schedule=target_steps)
            done += check
            curve.append({"step": done, "eval": evaluate(model, sets, device)})
        results[arm] = {"pre_steps": pre_done, "curve": curve,
                        "free": free_exact(model, sets["small"][:16], device),
                        "seconds": round(time.perf_counter() - t0, 1)}
        fin = curve[-1]["eval"]
        print(f"seed{seed} {arm:8} pre={pre_done} small content {fin['small']['content']:.2f} "
              f"exact {fin['small']['exact']:.2f} medium content {fin['medium']['content']:.2f}",
              flush=True)
    return results


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_runs = {}
    for seed in (0, 1, 2):
        all_runs[seed] = run_seed(seed, device)
    summary = {}
    for arm in ("none", "gated", "matched"):
        aucs, fins = [], []
        for seed in (0, 1, 2):
            curve = all_runs[seed][arm]["curve"]
            aucs.append(statistics.mean(c["eval"]["small"]["content"] for c in curve))
            fins.append(curve[-1]["eval"]["small"]["content"])
        summary[arm] = {"small_content_auc": round(statistics.mean(aucs), 3),
                        "auc_sd": round(statistics.pstdev(aucs), 3),
                        "small_content_final": round(statistics.mean(fins), 3),
                        "pre_steps": [all_runs[s][arm]["pre_steps"] for s in (0, 1, 2)]}
    print(json.dumps(summary, indent=2))
    out = HERE / "results" / "learnspeed_gated_nth.json"
    out.write_text(json.dumps({"summary": summary,
                               "runs": {str(k): v for k, v in all_runs.items()}},
                              indent=2), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
