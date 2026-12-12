"""Downstream pilot for the no-digit-merge tokenizer patch.

    python -m experiments.symbolic_foundations.digit_patch_train

Two identical small Qwen3-style models (training.model.build, the main
pipeline's architecture at 3XS size) train on the *same texts* — a
sample of datasets/en train records plus symbolic records — differing
only in tokenizer: original bpe8k vs the digit-patch variant
(digit_patch.py; same vocab, same ids, 97 merges removed). Equal
optimizer steps on both arms.

Measured, all teacher-forced on held-out records:
- symbolic digit-heavy cases: exact-answer and answer-token accuracy
  (packed digits are where the patch bites; spaced digits are the
  control surface);
- NSM en valid records: per-byte loss (total NLL / UTF-8 bytes of the
  predicted pieces — comparable across tokenizers, unlike per-token
  loss) and last-answer exact accuracy on arithmetic/words.

One seed: a pilot, sized to detect a large effect, not to settle one.
The publication-grade version is the same A/B in training/ at full
scale with >=2 seeds (REPORT.md §10).

Data: DATA.md section 7. Verify: VERIFY.md step 11. Results: REPORT.md section 10.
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

from experiments.symbolic_foundations.cases import make_record, prompt_of
from nsm.core.yamlio import loads as yaml_loads

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SYMBOLIC_CASES = ("copy_packed", "copy_spaced", "copy_digits", "copy_newline",
                  "copy_dash", "copy_bullet", "copy_arrow", "mul_table",
                  "add_100", "mul_large", "count_up", "copy_bytes",
                  "bytes_of_char", "powers_small", "div_mod", "copy_letters")
CFG = {"name": "digit-patch-pilot",
       "model": {"arch": "qwen3", "hidden_size": 96, "layers": 4, "heads": 3,
                 "kv_heads": 3, "head_dim": 32, "ffn": 288, "context": 256,
                 "rope_theta": 10000.0, "tie_embeddings": True},
       "data": {}, "train": {}}
CTX = 256


def texts_pool(seed: int, n_nsm: int, n_sym_per_case: int):
    rows = yaml_loads((ROOT / "datasets" / "en" / "records.yaml").read_text(encoding="utf-8"))
    rng = random.Random(seed)
    train_rows = [r["text"] for r in rows if r["split"] == "train"]
    valid_rows = [r for r in rows if r["split"] == "valid"]
    rng.shuffle(train_rows)
    texts = train_rows[:n_nsm]
    for case in SYMBOLIC_CASES:
        for i in range(n_sym_per_case):
            texts.append(make_record(case, "en", rng.choice(("md", "plain")),
                                     seed * 31 + i, "train").text())
    rng.shuffle(texts)
    return texts, valid_rows


def encode_text(tok, text: str, eos: int, prompt: str | None = None):
    ids = tok.encode(text).ids
    if prompt is None:
        return ids[:CTX], ids[:CTX]
    p = tok.encode(prompt).ids
    labels = [-100] * min(len(p), CTX) + ids[len(p):CTX]
    return ids[:CTX], labels[:CTX]


def batch_of(seqs, device):
    width = max(len(s[0]) for s in seqs)
    ids = torch.full((len(seqs), width), 0, dtype=torch.long)
    labels = torch.full((len(seqs), width), -100, dtype=torch.long)
    for r, (a, b) in enumerate(seqs):
        ids[r, :len(a)] = torch.tensor(a)
        labels[r, :len(b)] = torch.tensor(b[:len(a)])
    return ids.to(device), labels.to(device)


@torch.no_grad()
def eval_symbolic(model, tok, eos, device, seed):
    model.eval()
    out = {}
    for case in SYMBOLIC_CASES:
        recs = [make_record(case, "en", "md", 800_000 + i * 7, "test", scale="medium")
                for i in range(24)]
        exact = tok_hit = tok_tot = 0
        for rec in recs:
            # prompt and answer encoded separately: the conditional the
            # model actually generates from (a joint encode could merge
            # the prompt's trailing space into the answer's first token)
            p_ids = tok.encode(prompt_of(rec)).ids
            a_ids = tok.encode(rec.answer).ids
            ids = (p_ids + a_ids)[:CTX]
            labels = [-100] * len(p_ids) + a_ids
            labels = labels[:CTX]
            x = torch.tensor([ids], device=device)
            pred = model(x, use_cache=False).logits[:, :-1].argmax(-1)[0].cpu()
            tgt = torch.tensor(labels[1:])
            keep = tgt != -100
            exact += bool((pred[keep] == tgt[keep]).all())
            tok_hit += int((pred[keep] == tgt[keep]).sum())
            tok_tot += int(keep.sum())
        out[case] = {"exact": round(exact / len(recs), 3),
                     "token": round(tok_hit / max(1, tok_tot), 3)}
    model.train()
    return out


@torch.no_grad()
def eval_nsm(model, tok, eos, valid_rows, device, n=300):
    model.eval()
    rows = valid_rows[:n]
    nll = total_bytes = 0.0
    exact_by_type: dict[str, list[bool]] = {}
    for r in rows:
        text = r["text"]
        ids = tok.encode(text).ids[:CTX]
        x = torch.tensor([ids], device=device)
        logits = model(x, use_cache=False).logits[0, :-1].float()
        tgt = torch.tensor(ids[1:], device=device)
        loss = F.cross_entropy(logits, tgt, reduction="sum")
        nll += float(loss)
        total_bytes += len(tok.decode(ids).encode("utf-8"))
        if r["type"] in ("arithmetic", "words"):
            prompt, sep, answer = text.rpartition("\n< ")
            if sep:
                p_ids = tok.encode(prompt + "\n< ").ids
                a_ids = tok.encode(answer).ids
                both = torch.tensor([p_ids + a_ids], device=device)
                pred = model(both, use_cache=False).logits[0, len(p_ids) - 1:len(p_ids) - 1 + len(a_ids)].argmax(-1).cpu()
                ok = bool((pred == torch.tensor(a_ids)).all()) if a_ids else False
                exact_by_type.setdefault(r["type"], []).append(ok)
    model.train()
    return {"per_byte_nll": round(nll / max(1.0, total_bytes), 4),
            "last_answer_exact": {k: round(sum(v) / len(v), 3) for k, v in sorted(exact_by_type.items())}}


def one_arm(name: str, tok_path: Path, seed: int, steps: int, device: str, n_nsm: int = 6000) -> dict:
    from tokenizers import Tokenizer
    from training.model import build
    tok = Tokenizer.from_file(str(tok_path))
    eos = tok.token_to_id("<|endoftext|>")
    torch.manual_seed(seed)
    model = build(CFG, tok.get_vocab_size(), eos, seed).to(device)
    texts, valid_rows = texts_pool(seed, n_nsm, 400 if n_nsm == 0 else 250)
    seqs = [encode_text(tok, t, eos) for t in texts]
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.1, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    rng = random.Random(seed)
    model.train()
    t0 = time.perf_counter()
    for _ in range(steps):
        batch = [seqs[rng.randrange(len(seqs))] for _ in range(32)]
        ids, labels = batch_of(batch, device)
        with torch.autocast("cuda" if device == "cuda" else "cpu",
                            dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(ids, use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                                   labels[:, 1:].reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    seconds = round(time.perf_counter() - t0, 1)
    tok_vocab = tok.get_vocab_size()
    result = {"arm": name, "tokenizer": str(tok_path), "vocab": tok_vocab,
              "steps": steps, "seconds": seconds,
              "symbolic": eval_symbolic(model, tok, eos, device, seed),
              "nsm": eval_nsm(model, tok, eos, valid_rows, device)}
    sym_exact = sum(v["exact"] for v in result["symbolic"].values()) / len(result["symbolic"])
    sym_tok = sum(v["token"] for v in result["symbolic"].values()) / len(result["symbolic"])
    print(f"{name:12} {seconds}s symbolic exact {sym_exact:.3f} token {sym_tok:.3f} | "
          f"nsm per-byte {result['nsm']['per_byte_nll']} last-ans {result['nsm']['last_answer_exact']}",
          flush=True)
    result["symbolic_mean"] = {"exact": round(sym_exact, 3), "token": round(sym_tok, 3)}
    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--nsm", type=int, default=6000, help="NSM records in the pool; 0 = symbolic only")
    ap.add_argument("--out-suffix", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="experiments/symbolic_foundations/results/tokenizer_patch_train.json")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = [
        one_arm("original", ROOT / "training" / "tokenizers" / "bpe8k-d0.1.0" / "tokenizer.json",
                a.seed, a.steps, device, a.nsm),
        one_arm("patched", HERE / "tokenizers" / "bpe8k-nodigitmerge" / "tokenizer.json",
                a.seed, a.steps, device, a.nsm),
    ]
    out = Path(a.out)
    out.write_text(json.dumps({"config": vars(a), "arms": results}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
