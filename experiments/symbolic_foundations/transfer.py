"""Transfer pilot: does symbolic pretraining help the main corpus's
number-shaped records learn faster, at equal total steps?

    python -m experiments.symbolic_foundations.transfer

Two runs, same tiny byte model, same total optimizer steps:
- control: NSM records only (en, types arithmetic/numbers/sequence/
  spelling/words — the types whose surface is closest to the symbolic
  cases, and whose answers are words for numbers),
- symbolic-first: symbolic cases, then the same NSM records.
Evaluation is teacher-forced exact last-answer accuracy on held-out
`valid` records of those types. This is a pilot at pilot scale (a
4,000-record sample, ~900 steps), not the full-dataset A/B the main
training pipeline (training/, BPE, 512 tokens) would run; REPORT.md
states the full protocol and what this pilot can and cannot show.

Data: DATA.md section 7. Verify: VERIFY.md step 10. Results: REPORT.md section 5.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import torch

from experiments.symbolic_foundations.train_tiny import (
    BOS, EOS, PAD, TinyGPT, encode, pool_for, train,
)
from nsm.core.yamlio import loads as yaml_loads

TYPES = ("arithmetic", "numbers", "sequence", "spelling", "words")


def nsm_sample(n_train: int, n_eval: int, seed: int):
    rows = yaml_loads(open("datasets/en/records.yaml", encoding="utf-8").read())
    rng = random.Random(seed)
    train_rows = [r for r in rows if r["split"] == "train" and r["type"] in TYPES]
    valid_rows = [r for r in rows if r["split"] == "valid" and r["type"] in TYPES]
    rng.shuffle(train_rows); rng.shuffle(valid_rows)
    return train_rows[:n_train], valid_rows[:n_eval]


def encode_nsm(text: str):
    ids = [BOS] + encode(text) + [EOS]
    return ids, ids[:]


def last_answer_split(text: str):
    prompt, sep, answer = text.rpartition("\n< ")
    if not sep:
        return text, ""
    return prompt + "\n< ", answer


@torch.no_grad()
def evaluate_nsm(model, rows, device) -> dict:
    model.eval()
    hits: dict[str, list[bool]] = {}
    for start in range(0, len(rows), 16):
        chunk = rows[start:start + 16]
        seqs, spans = [], []
        for r in chunk:
            prompt, answer = last_answer_split(r["text"])
            p_ids = [BOS] + encode(prompt)
            a_ids = encode(answer) + [EOS]
            seqs.append((p_ids + a_ids)[:512])
            spans.append((len(p_ids), len(p_ids) + len(a_ids)))
        width = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), width), PAD, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
        pred = model(ids.to(device))[:, :-1].argmax(-1).cpu()
        for i, r in enumerate(chunk):
            a, b = spans[i]
            ok = bool((pred[i, a - 1:b - 1] == ids[i, a:b]).all())
            hits.setdefault(r["type"], []).append(ok)
    model.train()
    all_hits = [v for vs in hits.values() for v in vs]
    return {"mean": round(sum(all_hits) / max(1, len(all_hits)), 3), "n": len(all_hits),
            "by_type": {k: round(sum(v) / len(v), 3) for k, v in sorted(hits.items())}}


def one_run(name: str, symbolic_steps: int, nsm_steps: int, seed: int,
            n_train: int, n_eval: int, device: str) -> dict:
    torch.manual_seed(seed)
    model = TinyGPT().to(device)
    train_rows, valid_rows = nsm_sample(n_train, n_eval, seed)
    pool = [encode_nsm(r["text"]) for r in train_rows]
    t0 = time.perf_counter()
    if symbolic_steps:
        from experiments.symbolic_foundations.cases import CASES
        sym = pool_for(list(CASES), 96, seed + 1, "answer")
        train(model, sym, symbolic_steps, device, lr=2e-3, seed=seed)
    seconds_sym = time.perf_counter() - t0
    train(model, pool, nsm_steps, device, lr=2e-3, seed=seed + 5)
    result = {"name": name, "symbolic_steps": symbolic_steps, "nsm_steps": nsm_steps,
              "seconds": round(time.perf_counter() - t0, 1),
              "symbolic_seconds": round(seconds_sym, 1),
              "eval": evaluate_nsm(model, valid_rows, device)}
    print(f"{name}: {result['seconds']}s eval {result['eval']}", flush=True)
    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", type=int, default=900, help="total steps, split in the symbolic run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--out", default="experiments/symbolic_foundations/results/transfer.json")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = [
        one_run("nsm_only", 0, a.steps, a.seed, a.n_train, a.n_eval, device),
        one_run("symbolic_first", a.steps // 3, a.steps - a.steps // 3,
                a.seed, a.n_train, a.n_eval, device),
    ]
    from pathlib import Path
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
