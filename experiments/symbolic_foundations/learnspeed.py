"""Learn-speed protocol (v2): the prerequisite hypothesis tested the way
it is stated — a prerequisite should make its dependent case learn
*faster*, not merely coexist with it in a shuffled mixture.

    python -m experiments.symbolic_foundations.learnspeed --targets nth_symbol
    python -m experiments.symbolic_foundations.learnspeed            # all targets

For each target case, three arms share the model seed, the target
training stream and the held-out test records:
- `none`:      target cases only.
- `semantic`:  pretrain on the target's prerequisites (cases.PREREQ),
               then the identical target training.
- `scrambled`: pretrain on the same prerequisite records with answers
               permuted within each batch — same tokens, same format,
               no semantics. This is the control v1 lacked: it separates
               "exposure to the format" from "learning the skill".

Records are generated fresh per batch (no fixed pool to memorise),
English only, md/chat headers, small+medium scales for training; the
test set is fixed (fresh seeds, held-out combinations where finite)
and grouped by scale including `long`. Metrics per checkpoint:
exact-answer accuracy, content-token accuracy (answer bytes that are
alphanumeric or arithmetic symbols — spaces, commas and EOS excluded,
so separator guessing cannot inflate it), and free-generation exact
accuracy on a 16-record subset at the final checkpoint.

Two comparisons are reported: at equal *target* steps (does pretraining
help at all?) and at equal *total* steps (does it help net of its cost?).
Three seeds; means and standard deviations across seeds.

Data: DATA.md section 7. Verify: VERIFY.md step 8. Results: REPORT.md section 9 (v2).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.symbolic_foundations.cases import make_record
from experiments.symbolic_foundations.train_tiny import BOS, EOS, PAD, TinyGPT, encode_record, prompt_of, encode

HERE = Path(__file__).resolve().parent
TARGETS = {
    "nth_symbol": ("copy_spaced", "count_up"),
    "mul_as_add": ("add_ones_long", "mul_table"),
    "ring_direct": ("nth_symbol", "cyclic_next"),
}
CONTENT = set(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+-*/%()<>^!|")


def fresh_batch(cases, rng: random.Random, batch: int, scrambled: bool = False):
    seqs = []
    answers = []
    for _ in range(batch):
        case = rng.choice(cases)
        rec = make_record(case, "en", rng.choice(("md", "chat")),
                          rng.randrange(10 ** 9), "train",
                          scale=rng.choice(("small", "medium")))
        seqs.append(rec)
        answers.append(rec.answer)
    if scrambled:
        rng.shuffle(answers)
        # rebuild records with permuted answers (prompt unchanged)
        from dataclasses import replace
        seqs = [replace(r, answer=a) if a != r.answer else r
                for r, a in zip(seqs, answers)]
    return [encode_record(r) for r in seqs]


def train_steps(model, cases, steps, rng, device, scrambled=False, lr=2e-3, batch=64,
                opt=None, sched=None, total_for_schedule=None):
    if opt is None:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, total_steps=total_for_schedule or steps)
    model.train()
    for _ in range(steps):
        seqs = fresh_batch(cases, rng, batch, scrambled)
        width = max(len(s[0]) for s in seqs)
        ids = torch.full((len(seqs), width), PAD, dtype=torch.long)
        labels = torch.full((len(seqs), width), -100, dtype=torch.long)
        for r, (a, b) in enumerate(seqs):
            ids[r, :len(a)] = torch.tensor(a)
            labels[r, :len(b)] = torch.tensor(b)
        ids, labels = ids.to(device), labels.to(device)
        with torch.autocast("cuda" if device == "cuda" else "cpu",
                            dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(ids)
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                                   labels[:, 1:].reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    return float(loss), opt, sched


def test_set(target: str):
    out = {}
    for scale in ("small", "medium", "long"):
        out[scale] = [make_record(target, "en", "md" if i % 2 else "chat",
                                  900_000 + i * 17, "test", scale=scale)
                      for i in range(32)]
    return out


@torch.no_grad()
def evaluate(model, sets, device):
    model.eval()
    summary = {}
    for scale, recs in sets.items():
        seqs = [encode_record(r) for r in recs]
        exact = content_hit = content_tot = 0
        for start in range(0, len(seqs), 32):
            chunk = seqs[start:start + 32]
            width = max(len(s[0]) for s in chunk)
            ids = torch.full((len(chunk), width), PAD, dtype=torch.long)
            labels = torch.full((len(chunk), width), -100, dtype=torch.long)
            for r, (a, b) in enumerate(chunk):
                ids[r, :len(a)] = torch.tensor(a)
                labels[r, :len(b)] = torch.tensor(b)
            pred = model(ids.to(device))[:, :-1].argmax(-1).cpu()
            tgt = labels[:, 1:]
            for row in range(len(chunk)):
                keep = tgt[row] != -100
                exact += bool((pred[row][keep] == tgt[row][keep]).all())
                for p, t in zip(pred[row][keep].tolist(), tgt[row][keep].tolist()):
                    if (t - 3) % 256 in CONTENT:
                        content_tot += 1
                        content_hit += int(p == t)
        summary[scale] = {"exact": round(exact / len(seqs), 3),
                          "content": round(content_hit / max(1, content_tot), 3)}
    model.train()
    return summary


@torch.no_grad()
def free_exact(model, recs, device, max_new: int = 48) -> float:
    model.eval()
    hits = 0
    for rec in recs:
        ids = [BOS] + encode(prompt_of(rec))
        cur = torch.tensor([ids], device=device)
        out = []
        for _ in range(max_new):
            logits = model(cur)
            nxt = int(logits[0, -1].argmax())
            if nxt == EOS:
                break
            out.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], device=device)], dim=1)
        text = bytes((b - 3) % 256 for b in out if b >= 3).decode("utf-8", "ignore").strip()
        hits += int(text == rec.answer.strip())
    model.train()
    return round(hits / max(1, len(recs)), 3)


def one_run(target, arm, seed, pre_steps, target_steps, check_every, device):
    torch.manual_seed(seed)
    rng = random.Random(10_000 + seed)
    model = TinyGPT().to(device)
    sets = test_set(target)
    curve = []
    t0 = time.perf_counter()
    if arm != "none":
        train_steps(model, list(TARGETS[target]), pre_steps, rng, device,
                    scrambled=(arm == "scrambled"))
    done = 0
    opt = sched = None
    while done < target_steps:
        _, opt, sched = train_steps(model, [target], check_every, rng, device,
                                    opt=opt, sched=sched,
                                    total_for_schedule=target_steps)
        done += check_every
        curve.append({"target_step": done,
                      "total_step": done + (0 if arm == "none" else pre_steps),
                      "eval": evaluate(model, sets, device)})
    free = free_exact(model, sets["small"][:16], device)
    return {"target": target, "arm": arm, "seed": seed,
            "pre_steps": 0 if arm == "none" else pre_steps,
            "seconds": round(time.perf_counter() - t0, 1),
            "curve": curve, "free_exact_small16": free}


def summarise(runs):
    out = {}
    for (target, arm), group in sorted(_group(runs).items()):
        entry = {}
        steps = [c["target_step"] for c in group[0]["curve"]]
        for step in steps:
            for scale in ("small", "medium", "long"):
                for metric in ("exact", "content"):
                    vals = [next(c for c in r["curve"] if c["target_step"] == step)
                            ["eval"][scale][metric] for r in group]
                    entry[f"{scale}_{metric}_at{step}"] = {
                        "mean": round(statistics.mean(vals), 3),
                        "sd": round(statistics.pstdev(vals), 3) if len(vals) > 1 else 0.0}
        entry["free_exact_small16"] = {
            "mean": round(statistics.mean(r["free_exact_small16"] for r in group), 3)}
        entry["seconds_mean"] = round(statistics.mean(r["seconds"] for r in group), 1)
        out[f"{target}/{arm}"] = entry
    return out


def _group(runs):
    g = {}
    for r in runs:
        g.setdefault((r["target"], r["arm"]), []).append(r)
    return g


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--targets", default=",".join(TARGETS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--pre-steps", type=int, default=150)
    ap.add_argument("--target-steps", type=int, default=300)
    ap.add_argument("--check-every", type=int, default=50)
    ap.add_argument("--out", default="experiments/symbolic_foundations/results/learnspeed.json")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = []
    for target in a.targets.split(","):
        for arm in ("none", "semantic", "scrambled"):
            for seed in (int(s) for s in a.seeds.split(",")):
                r = one_run(target, arm, seed, a.pre_steps, a.target_steps,
                            a.check_every, device)
                fin = r["curve"][-1]["eval"]
                print(f"{target:14} {arm:10} seed{seed}  "
                      f"small content {fin['small']['content']:.2f} exact {fin['small']['exact']:.2f} | "
                      f"medium content {fin['medium']['content']:.2f} | long content {fin['long']['content']:.2f} | "
                      f"free {r['free_exact_small16']:.2f} ({r['seconds']}s)", flush=True)
                runs.append(r)
    result = {"config": vars(a), "runs": runs, "summary": summarise(runs)}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and a.targets != ",".join(TARGETS):
        old = json.loads(out.read_text(encoding="utf-8"))
        keep = [r for r in old.get("runs", []) if r["target"] not in a.targets.split(",")]
        runs = keep + runs
        result = {"config": vars(a), "runs": runs, "summary": summarise(runs)}
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
