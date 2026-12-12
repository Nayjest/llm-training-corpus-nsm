"""A super-small byte-level model for fast ablation runs (the goal is
under a minute a run, not a leaderboard).

    python -m experiments.symbolic_foundations.train_tiny --mode shuffled --steps 400
    python -m experiments.symbolic_foundations.train_tiny --mode staged --steps-per-level 120
    python -m experiments.symbolic_foundations.train_tiny --drop copy_digits,copy_spaced --steps 400

Design choices, each tied to a literature point (RESEARCH.md):
- byte-level tokens (UTF-8 bytes): no BPE merges to hide a digit inside
  a token — the model's alphabet is the corpus's bytes, and spaced
  digits are one token a digit by construction. The probe script
  measures the same question for the BPE the main training uses.
- loss on the answer only by default (the prompt is given, the answer
  is the skill being measured); `--loss all` trains the whole record.
- evaluation is teacher-forced exact-answer accuracy (every answer
  token the argmax, given the true prefix): fast, parallel, and a
  lower bound flavour of free generation. A greedy free-run check on
  a small subset is in `evaluate_free` in run_matrix.py's report.
- modes: `shuffled` (all selected levels mixed, the control),
  `staged` (levels added L0->L4 in turn, cumulative pool — the
  curriculum whose prerequisites should already be mastered).
  `--drop CASE,...` ablates a case or family: the dependency test.

Data: DATA.md section 7 (pool, encoding, loss). Verify: VERIFY.md steps 6-7.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import zlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.symbolic_foundations.cases import (
    CASES, HEADERS, LANGS, LEVEL_ORDER, Record, make_record, prompt_of,
)

HERE = Path(__file__).resolve().parent
PAD, BOS, EOS = 0, 1, 2
VOCAB = 3 + 256
CTX = 512


def encode(text: str) -> list[int]:
    return [b + 3 for b in text.encode("utf-8")]


def encode_record(rec: Record, loss: str = "answer") -> tuple[list[int], list[int]]:
    """(input ids, label ids with -100 where not trained)."""
    from experiments.symbolic_foundations.cases import assistant_text
    prompt = prompt_of(rec)
    answer = assistant_text(rec) if rec.header == "chat_think" else rec.answer
    p_ids = [BOS] + encode(prompt)
    a_ids = encode(answer) + [EOS]
    ids = (p_ids + a_ids)[:CTX]
    if loss == "all":
        labels = ids[:]
    else:
        labels = [-100] * len(p_ids) + a_ids
        labels = labels[:CTX]
    return ids, labels


class RotaryAttention(nn.Module):
    """Multi-head attention with rotary position embeddings (the main
    pipeline's Qwen3 scheme), for the architecture control in REPORT
    §12.4: positional tasks may fail from absolute positions rather
    than from the data."""

    def __init__(self, d: int, heads: int, theta: float = 10000.0):
        super().__init__()
        self.heads, self.dh, self.theta = heads, d // heads, theta
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def _rope(self, x):
        T, dh = x.shape[2], self.dh
        freqs = torch.exp(torch.arange(0, dh, 2, device=x.device).float()
                          * (-math.log(self.theta) / dh))
        ang = torch.einsum("t,f->tf", torch.arange(T, device=x.device).float(), freqs)
        cos, sin = ang.cos(), ang.sin()
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

    def forward(self, x, pad_mask):
        B, T, _ = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = self._rope(qkv[0]), self._rope(qkv[1]), qkv[2]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), 1)
        if pad_mask is not None:
            mask = mask[None, None] + torch.where(
                pad_mask[:, None, None, :], float("-inf"), 0.0)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(a.transpose(1, 2).reshape(B, T, -1))


class Block(nn.Module):
    def __init__(self, d: int, heads: int, pos: str = "absolute"):
        super().__init__()
        self.ln1, self.ln2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.pos_kind = pos
        self.attn = (RotaryAttention(d, heads) if pos == "rope"
                     else nn.MultiheadAttention(d, heads, batch_first=True))
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask, pad_mask):
        h = self.ln1(x)
        if self.pos_kind == "rope":
            a = self.attn(h, pad_mask)
        else:
            a, _ = self.attn(h, h, h, attn_mask=mask, key_padding_mask=pad_mask,
                             need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, d: int = 128, layers: int = 4, heads: int = 4,
                 pos: str = "absolute"):
        super().__init__()
        self.pos_kind = pos
        self.emb = nn.Embedding(VOCAB, d, padding_idx=PAD)
        self.pos = nn.Embedding(CTX, d) if pos == "absolute" else None
        nn.init.normal_(self.emb.weight, std=0.02)   # nn.Embedding defaults to std 1
        if self.pos is not None:
            nn.init.normal_(self.pos.weight, std=0.02)
        with torch.no_grad():
            self.emb.weight[PAD].zero_()
        self.blocks = nn.ModuleList(Block(d, heads, pos) for _ in range(layers))
        self.ln = nn.RMSNorm(d)
        self.head = nn.Linear(d, VOCAB, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, ids):
        seq = ids.shape[1]
        mask = torch.triu(torch.full((seq, seq), float("-inf"), device=ids.device), 1)
        pad_mask = ids == PAD
        x = self.emb(ids)
        if self.pos is not None:
            x = x + self.pos(torch.arange(seq, device=ids.device))[None]
        for block in self.blocks:
            x = block(x, mask, pad_mask)
        return self.head(self.ln(x))


def make_recs(cases: list[str], n_per_case: int, seed: int, split: str) -> list[Record]:
    out = []
    rng = random.Random(seed)
    for case in cases:
        for i in range(n_per_case):
            lang = rng.choice(LANGS)
            header = rng.choice(HEADERS)
            out.append(make_record(case, lang, header,
                                   seed * 7919 + i * 31 + zlib.crc32(case.encode()) % 997, split))
    return out


def batches(seqs, batch_size: int, rng: random.Random):
    order = list(range(len(seqs)))
    rng.shuffle(order)
    for i in range(0, len(order), batch_size):
        chunk = [seqs[j] for j in order[i:i + batch_size]]
        width = max(len(s[0]) for s in chunk)
        ids = torch.full((len(chunk), width), PAD, dtype=torch.long)
        labels = torch.full((len(chunk), width), -100, dtype=torch.long)
        for r, (a, b) in enumerate(chunk):
            ids[r, :len(a)] = torch.tensor(a)
            labels[r, :len(b)] = torch.tensor(b)
        yield ids, labels


@torch.no_grad()
def evaluate_exact(model, recs: list[Record], device, per_case: int = 16) -> dict:
    """Teacher-forced exact-answer accuracy per case and per scale."""
    model.eval()
    by_case: dict[str, list] = {}
    for rec in recs:
        by_case.setdefault(rec.case, []).append(rec)
    result = {}
    tok_hits: dict[str, list[int]] = {}
    for case, items in sorted(by_case.items()):
        items = items[:per_case]
        hits_by_scale: dict[str, list[bool]] = {}
        seqs = [encode_record(r) for r in items]
        # batches() shuffles; evaluate in fixed order instead, row by row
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
                ok = bool((pred[row][keep] == tgt[row][keep]).all()) if keep.any() else False
                hits_by_scale.setdefault(items[start + row].scale, []).append(ok)
                tok_hits[case] = tok_hits.get(case, [0, 0])
                tok_hits[case][0] += int((pred[row][keep] == tgt[row][keep]).sum())
                tok_hits[case][1] += int(keep.sum())
        total = sum(len(vs) for vs in hits_by_scale.values()) or 1
        result[case] = {
            "accuracy": round(sum(v for vs in hits_by_scale.values() for v in vs) / total, 3),
            "token_accuracy": round(tok_hits[case][0] / max(1, tok_hits[case][1]), 3),
            "n": total,
            "by_scale": {s: round(sum(vs) / len(vs), 3) for s, vs in sorted(hits_by_scale.items())},
        }
    model.train()
    return result


def train(model, pool: list[tuple[list[int], list[int]]], steps: int, device,
          lr: float = 1e-3, batch_size: int = 64, seed: int = 0) -> float:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, steps))
    rng = random.Random(seed)
    model.train()
    t0 = time.perf_counter()
    step = 0
    while step < steps:
        for ids, labels in batches(pool, batch_size, rng):
            if step >= steps:
                break
            ids, labels = ids.to(device), labels.to(device)
            with torch.autocast("cuda" if device == "cuda" else "cpu",
                                dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(ids)
                loss = F.cross_entropy(
                    logits[:, :-1].reshape(-1, VOCAB).float(), labels[:, 1:].reshape(-1),
                    ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
    return time.perf_counter() - t0


def pool_for(cases: list[str], n_per_case: int, seed: int, loss: str):
    recs = make_recs(cases, n_per_case, seed, "train")
    return [encode_record(r, loss) for r in recs]


def selected_cases(levels: str, drop: str, only: str | None) -> list[str]:
    keep_levels = set(levels.split(",")) if levels else set(LEVEL_ORDER)
    dropped = set(drop.split(",")) if drop else set()
    out = []
    for case, (level, _i, _p) in CASES.items():
        if level not in keep_levels or case in dropped:
            continue
        if only and case not in only.split(","):
            continue
        out.append(case)
    return out


def run(args) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    cases = selected_cases(args.levels, args.drop, args.only)
    model = TinyGPT(d=args.dim, layers=args.layers, heads=args.heads).to(device)
    log = []
    t_start = time.perf_counter()
    if args.mode == "staged":
        order = (getattr(args, "order", None) or ",".join(LEVEL_ORDER)).split(",")
        replay = getattr(args, "replay", "cumulative")
        cumulative: list[str] = []
        for level in order:
            if args.levels and level not in args.levels.split(","):
                continue
            current = [c for c in cases if CASES[c][0] == level]
            cumulative += current
            stage_cases = cumulative if replay == "cumulative" else current
            if not stage_cases:
                continue
            pool = pool_for(stage_cases, args.n_per_case, args.seed + 1, args.loss)
            seconds = train(model, pool, args.steps_per_level, device,
                            lr=args.lr, batch_size=args.batch, seed=args.seed)
            ev = evaluated(model, args, device)
            steps_done = args.steps_per_level
            rounds = 1
            # mastery gating: stay on this level (extra rounds on the
            # cumulative pool) until the level's own test cases pass the
            # threshold, or the round cap is hit — the transition is by
            # test result, not by an empirically fixed step count
            mastery = getattr(args, "mastery", None)
            while mastery and rounds < getattr(args, "mastery_rounds", 3):
                lvl_acc = ev["by_level"].get(level, 0.0)
                if lvl_acc >= mastery:
                    break
                seconds += train(model, pool, args.steps_per_level, device,
                                 lr=args.lr, batch_size=args.batch,
                                 seed=args.seed + rounds)
                rounds += 1
                steps_done += args.steps_per_level
                ev = evaluated(model, args, device)
            log.append({"stage": level, "steps": steps_done, "rounds": rounds,
                        "seconds": round(seconds, 1), "accuracy": ev})
    else:
        pool = pool_for(cases, args.n_per_case, args.seed + 1, args.loss)
        total = args.steps
        checks = sorted({max(1, total // 2), total})
        done = 0
        for target in checks:
            seconds = train(model, pool, target - done, device, lr=args.lr,
                            batch_size=args.batch, seed=args.seed + done)
            done = target
            ev = evaluated(model, args, device)
            log.append({"stage": f"step{target}", "steps": target,
                        "seconds": round(seconds, 1), "accuracy": ev})
    params = sum(p.numel() for p in model.parameters())
    result = {
        "name": args.name, "mode": args.mode, "seed": args.seed,
        "device": device, "parameters": params,
        "config": {"steps": args.steps, "steps_per_level": args.steps_per_level,
                   "order": getattr(args, "order", None), "replay": getattr(args, "replay", None),
                   "mastery": getattr(args, "mastery", None),
                   "n_per_case": args.n_per_case, "loss": args.loss, "lr": args.lr,
                   "batch": args.batch, "dim": args.dim, "layers": args.layers,
                   "levels": args.levels, "drop": args.drop, "only": args.only,
                   "cases": cases},
        "seconds": round(time.perf_counter() - t_start, 1),
        "log": log,
        "final": log[-1]["accuracy"] if log else {},
    }
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{args.name}: {result['seconds']}s, {(result['final'].get('mean') or 0):.3f} mean "
              f"-> {args.out}")
    return result


_EVAL_CACHE: dict = {}


def evaluated(model, args, device) -> dict:
    key = (tuple(selected_cases("L0,L1,L2,L3,L4", "", None)), args.eval_per_case, args.seed)
    if key not in _EVAL_CACHE:
        recs = make_recs(list(CASES), max(args.eval_per_case * 2, args.eval_per_case),
                         args.seed + 777, "test")
        _EVAL_CACHE[key] = recs
    acc = evaluate_exact(model, _EVAL_CACHE[key], device, per_case=args.eval_per_case)
    vals = [v["accuracy"] for v in acc.values()]
    toks = [v["token_accuracy"] for v in acc.values()]
    lvl: dict[str, list] = {}
    lvl_tok: dict[str, list] = {}
    for case, v in acc.items():
        lvl.setdefault(CASES[case][0], []).append(v["accuracy"])
        lvl_tok.setdefault(CASES[case][0], []).append(v["token_accuracy"])
    return {"mean": round(sum(vals) / max(1, len(vals)), 3),
            "mean_token": round(sum(toks) / max(1, len(toks)), 3),
            "by_level": {k: round(sum(v) / len(v), 3) for k, v in sorted(lvl.items())},
            "by_level_token": {k: round(sum(v) / len(v), 3) for k, v in sorted(lvl_tok.items())},
            "by_case": acc}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", default="shuffled")
    ap.add_argument("--mode", choices=("shuffled", "staged"), default="shuffled")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--steps-per-level", type=int, default=120)
    ap.add_argument("--mastery", type=float, default=None,
                    help="staged only: exact-answer threshold a level must reach on test cases before moving on")
    ap.add_argument("--mastery-rounds", type=int, default=3)
    ap.add_argument("--order", default=",".join(LEVEL_ORDER),
                    help="staged only: level order, e.g. L4,L3,L2,L1,L0 for reverse")
    ap.add_argument("--replay", choices=("cumulative", "pure"), default="cumulative",
                    help="staged only: cumulative keeps earlier levels in the pool; pure trains level by level")
    ap.add_argument("--n-per-case", type=int, default=160)
    ap.add_argument("--eval-per-case", type=int, default=16)
    ap.add_argument("--loss", choices=("answer", "all"), default="answer")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--levels", default=",".join(LEVEL_ORDER))
    ap.add_argument("--drop", default="")
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = run(args)
    print(f"mean exact-answer accuracy {res['final'].get('mean')}; by level "
          f"{res['final'].get('by_level')}")


if __name__ == "__main__":
    main()
