"""Learnability screen: can a model learn each target skill from these
exercises alone, at two sizes, and how many repetitions does it take?

    python -m experiments.symbolic_foundations.learnable --sizes S --range 0:19
    python -m experiments.symbolic_foundations.learnable --sizes L --range 19:37

Protocol per case: a fixed pool of train records (en, md header —
surface variation stripped out so the measurement is about the skill;
--pool, default 192 — the repetition axis below; 8192 approximates
one pass over a maximal fresh set, see REPORT §19), test on held-out
records (en/md, medium scale, fresh seeds; --test-n, default 24)
plus the first 24 pool records (memorisation readout). Accuracy is
teacher-forced (learnspeed.evaluate): content accuracy pools every
answer token that is alphanumeric or an arithmetic symbol across
all test records (spaces, commas, EOS excluded); exact accuracy is
the fraction of test records with every answer token correct.
Training samples batches of 128 with replacement; checkpoints at
cumulative steps 15/45/135/405, i.e. repetitions (samples seen /
pool size) of 10/30/90/270 epochs over a 192 pool. Optimal
repetitions per case = the earliest checkpoint whose test content
accuracy is within 0.02 of the best.

Sizes: S = TinyGPT d128×4 (~0.9M), L = d192×5 (~2.4M), both byte-level
with learned absolute positions (the pilot architecture of REPORT §9;
RoPE control is §12.4's future work). One seed: this is a screen for
trainable / not-at-budget classification, not a powered comparison.

Output merges into results/learnable.json keyed by (case, size), so
the screen can run in chunks by --range/--sizes.
Data: DATA.md §7. Verify: VERIFY.md (addendum step). Results: REPORT §13.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.symbolic_foundations.cases import CASES, make_record
from experiments.symbolic_foundations.learnspeed import evaluate
from experiments.symbolic_foundations.train_tiny import PAD, TinyGPT, encode_record

HERE = Path(__file__).resolve().parent
SIZES = {"S": dict(d=128, layers=4, heads=4), "L": dict(d=192, layers=5, heads=6)}
CHECKPOINTS = (15, 45, 135, 405)
BATCH = 128
POOL_N = 192


def run_case(case: str, size: str, seed: int, device: str, pool_n: int = POOL_N,
             pos: str = "absolute", checkpoints=CHECKPOINTS, header: str = "md",
             test_n: int = 24) -> dict:
    torch.manual_seed(seed)
    rng = random.Random(400_000 + seed)
    model = TinyGPT(**SIZES[size], pos=pos).to(device)
    pool = [make_record(case, "en", header, 100_000 + i, "train") for i in range(pool_n)]
    test = [make_record(case, "en", header, 200_000 + i * 7, "test", scale="medium")
            for i in range(test_n)]
    seqs = [encode_record(r) for r in pool]
    width = max(len(s[0]) for s in seqs)
    pool_ids = torch.full((len(seqs), width), PAD, dtype=torch.long)
    pool_labels = torch.full((len(seqs), width), -100, dtype=torch.long)
    for r, (a, b) in enumerate(seqs):
        pool_ids[r, :len(a)] = torch.tensor(a)
        pool_labels[r, :len(b)] = torch.tensor(b[:len(a)])
    pool_ids, pool_labels = pool_ids.to(device), pool_labels.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3,
                                                total_steps=checkpoints[-1])
    curve = []
    done = 0
    t0 = time.perf_counter()
    model.train()
    for target_step in checkpoints:
        while done < target_step:
            idx = torch.tensor([rng.randrange(len(seqs)) for _ in range(BATCH)],
                               device=device)
            ids, labels = pool_ids[idx], pool_labels[idx]
            with torch.autocast("cuda" if device == "cuda" else "cpu",
                                dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(ids)
                loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                                       labels[:, 1:].reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            done += 1
        ev = evaluate(model, {"test": test, "train": pool[:24]}, device)
        curve.append({"step": done, "repetitions": round(done * BATCH / pool_n, 1),
                      "test_exact": ev["test"]["exact"], "test_content": ev["test"]["content"],
                      "train_content": ev["train"]["content"]})
    best = max(c["test_content"] for c in curve)
    optimal = next(c for c in curve if c["test_content"] >= best - 0.02)
    verdict = "learnable" if best >= 0.8 else "partial" if best >= 0.5 else "not_at_budget"
    return {"case": case, "level": CASES[case][0], "size": size, "pos": pos, "header": header,
            "test_n": test_n,
            "params": sum(p.numel() for p in model.parameters()),
            "seconds": round(time.perf_counter() - t0, 1), "curve": curve,
            "best_test_content": best, "optimal_repetitions": optimal["repetitions"],
            "optimal_step": optimal["step"],
            "steps_to_content_0.8": next((c["step"] for c in curve
                                         if c["test_content"] >= 0.8), None),
            "final_train_minus_test": round(curve[-1]["train_content"] - curve[-1]["test_content"], 3),
            "verdict": verdict}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", help="comma list; default: all in CASES order")
    ap.add_argument("--range", default=None, help="slice start:end into CASES order")
    ap.add_argument("--sizes", default="S,L")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool", type=int, default=POOL_N,
                    help="unique train records per case (default 192; 768 tests the memorisation hypothesis)")
    ap.add_argument("--pos", choices=("absolute", "rope", "none"), default="absolute",
                    help="position scheme (architecture control, REPORT §12.4/§16)")
    ap.add_argument("--extra-steps", type=int, default=CHECKPOINTS[-1],
                    help="final checkpoint step; >405 extends the repetitions axis")
    ap.add_argument("--header", default="md",
                    help="header shape for pool and test records (e.g. chat_think)")
    ap.add_argument("--test-n", type=int, default=24,
                    help="held-out test records (default 24; 128 granular enough for content/exact)")
    ap.add_argument("--out", default="experiments/symbolic_foundations/results/learnable.json")
    a = ap.parse_args()
    names = list(CASES)
    if a.range:
        lo, hi = a.range.split(":")
        names = names[int(lo):int(hi) if hi else None]
    if a.cases:
        names = a.cases.split(",")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    runs = {}
    if out.exists():
        runs = {(r["case"], r["size"]): r
                for r in json.loads(out.read_text(encoding="utf-8"))["runs"]}
    checkpoints = tuple(c for c in CHECKPOINTS if c < a.extra_steps) + (a.extra_steps,)
    for case in names:
        for size in a.sizes.split(","):
            r = run_case(case, size, a.seed, device, pool_n=a.pool, pos=a.pos,
                         checkpoints=checkpoints, header=a.header, test_n=a.test_n)
            r["pool"] = a.pool
            runs[(case, size)] = r
            print(f"{case:22} {r['level']} size {size} best_content {r['best_test_content']:.2f} "
                  f"opt_rep {r['optimal_repetitions']} verdict {r['verdict']} ({r['seconds']}s)",
                  flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            out.write_text(json.dumps(
                {"config": {"sizes": SIZES, "checkpoints": checkpoints,
                            "batch": BATCH, "pool": a.pool, "pos": a.pos,
                            "test_n": a.test_n, "seed": a.seed},
                 "runs": [runs[k] for k in sorted(runs, key=lambda k: (list(CASES).index(k[0]), k[1]))]},
                ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {a.out} ({len(runs)} runs)")


if __name__ == "__main__":
    main()
