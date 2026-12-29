"""Step 2: one experiment, three arms, on the same records.

    python -m experiments.text_thinking.run pool                       # the records, once
    python -m experiments.text_thinking.run train <base> --arm think --seed 0
    python -m experiments.text_thinking.run eval <base> --arm think --seed 0
    python -m experiments.text_thinking.run bench <base> --arm think --seed 0

A trained model S goes on training for STEPS steps. Half of each batch
is the release's own train records (all its languages, as the model read
them), half fresh records of the four families (hops.py) in English,
Spanish, Polish and Ukrainian, written the arm's way:

- `direct`: the answers as the corpus writes them;
- `think`: every chain question's answer line begins with its thinking,
  «< <think>…</think> Answer.», one step or more;
- `adaptive`: thinking only where the question needs two steps or more.

The arms read the same records in the same order, for the same number of
steps; only the answer lines differ. `eval` asks fresh test records:
each question in a wording no record uses (thinking.NOVEL, English and
Ukrainian) and in the corpus's own, right after the text. `bench` asks
bench/ as training.bench does, with any thinking cut from the answer.
`--arm base` evaluates the model as it was.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
import os
SCRATCH = Path(os.environ.get("TEXT_THINKING_WORK", HERE / "work"))    # pools and fine-tuned weights
LANGS = ("en", "es", "pl", "uk")
NOVEL_LANGS = ("en", "uk")
POOL_COUNT = 400            # records of each kind for training
TEST_COUNT = 30             # records of each kind for testing
STEPS = 800
BATCH = 32                  # rows of CONTEXT tokens: half replay, half family records
CONTEXT = 512
LR = 2e-4
WARMUP = 20
ARMS = ("direct", "think", "adaptive")


def _records(salt: str, count: int, langs) -> list[dict]:
    from nsm.core.words import Language
    from experiments.text_thinking.data import fresh
    from experiments.text_thinking.hops import FAMILIES, steps
    from experiments.text_thinking.thinking import novel, thought
    out = []
    for code in langs:
        lang = Language.load(code)
        for fam in FAMILIES:
            for r, text in fresh(fam, salt, count, lang):
                lines = text.split("\n")
                first = next(i for i, l in enumerate(lines) if l.startswith("> "))
                qs = []
                for k, q in enumerate(r.questions):
                    n = steps(fam, r, q)
                    gold = lines[first + 2 * k + 1][2:]
                    row = {"steps": n, "q": lines[first + 2 * k][2:], "a": gold,
                           "think": thought(fam, lang, r, q) if n else []}
                    if code in NOVEL_LANGS and n:
                        found = novel(lang, fam, r, q, gold)
                        if found:
                            row["novel_q"], row["novel_a"] = found
                    qs.append(row)
                out.append({"lang": code, "family": fam, "kind": r.kind,
                            "opening": lines[:first], "questions": qs})
    return out


def pool(args) -> None:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    t = time.time()
    train = _records("train", POOL_COUNT, LANGS)
    test = _records("test", TEST_COUNT, LANGS)
    seen = {"\n".join(r["opening"]) for r in train}
    test = [r for r in test if "\n".join(r["opening"]) not in seen]
    for name, recs in (("train", train), ("test", test)):
        (SCRATCH / f"{name}.json").write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")
    print(f"train {len(train)}, test {len(test)} records, {time.time() - t:.0f} s")


def written(rec: dict, arm: str) -> str:
    from experiments.text_thinking.thinking import think_line
    out = list(rec["opening"])
    for q in rec["questions"]:
        n, a = q["steps"], q["a"]
        if n and (arm == "think" or (arm == "adaptive" and n >= 2)):
            a = think_line(q["think"], a)
        out += [f"> {q['q']}", f"< {a}"]
    return "\n".join(out)


def _replay() -> list[str]:
    from training.common import REPO
    out = []
    for lang in ("de", "en", "es", "fr", "pl", "uk"):
        text = (REPO / "datasets" / lang / "train.txt").read_text(encoding="utf-8")
        out += [r for r in text.split("\n\n") if r.strip()]
    return out


def _rows(tok, eos: int, texts: list[str], rows: int, rng: random.Random):
    """`rows` rows of CONTEXT + 1 tokens (an int32 array), records packed
    end to end in a shuffled order, each after <|endoftext|>."""
    import numpy as np
    order = list(range(len(texts)))
    rng.shuffle(order)
    out = np.empty((rows, CONTEXT + 1), dtype=np.int32)
    stream, n, i = [], 0, 0
    while n < rows:
        while len(stream) < CONTEXT + 1:
            stream += [eos] + tok.encode(texts[order[i % len(order)]], add_special_tokens=False)
            i += 1
        out[n] = stream[:CONTEXT + 1]
        stream = stream[CONTEXT + 1:]
        n += 1
    return out


def _model(base: str):
    from transformers import PreTrainedTokenizerFast
    from training.common import EOS
    from training.model import load_model
    tok = PreTrainedTokenizerFast.from_pretrained(base)
    return load_model(base).cuda(), tok, tok.convert_tokens_to_ids(EOS)


def _name(args) -> str:
    return f"{args.arm}_s{args.seed}"


def _base_seed(base: str) -> str:
    return Path(base).parent.name[-2:]


def train(args) -> None:
    import torch
    model, tok, eos = _model(args.base)
    recs = json.loads((SCRATCH / "train.json").read_text(encoding="utf-8"))
    family = [written(r, args.arm) for r in recs]
    half = BATCH // 2
    import numpy as np
    family_tokens = sum(len(tok.encode(t, add_special_tokens=False)) + 1 for t in family)
    fam_rows = _rows(tok, eos, family, args.steps * half, random.Random(f"family:{args.seed}"))
    replay = _replay()
    rep_rows = _rows(tok, eos, replay, args.steps * half, random.Random(f"replay:{args.seed}"))
    records = len(family)
    del replay, family, recs
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    rest = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}],
                            lr=LR, betas=(0.9, 0.95))

    def lr_at(step):
        if step < WARMUP:
            return LR * (step + 1) / WARMUP
        return LR * 0.5 * (1 + math.cos(math.pi * (step - WARMUP) / max(1, args.steps - WARMUP)))
    model.train()
    torch.manual_seed(args.seed)
    log, start = [], time.time()
    for step in range(args.steps):
        rows = np.concatenate([fam_rows[step * half:(step + 1) * half], rep_rows[step * half:(step + 1) * half]])
        x = torch.from_numpy(rows).long().cuda()
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x[:, :-1]).logits
        loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                                 x[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0 or step == args.steps - 1:
            log.append({"step": step, "loss": round(loss.item(), 4)})
    seconds = time.time() - start
    out = SCRATCH / "ckpt"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / f"{_name(args)}.pt")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"train_{_name(args)}.json").write_text(json.dumps(
        {"arm": args.arm, "seed": args.seed, "base": args.base, "steps": args.steps,
         "seconds": round(seconds, 1), "family_pool_tokens": family_tokens,
         "family_records": records, "log": log}, indent=1), encoding="utf-8")
    print(f"{_name(args)}: {seconds:.0f} s, loss {log[-1]['loss']}, pool {family_tokens} tokens")


def _loaded(args):
    import torch
    model, tok, eos = _model(args.base)
    if args.arm != "base":
        model.load_state_dict(torch.load(SCRATCH / "ckpt" / f"{_name(args)}.pt", map_location="cuda"))
    return model.eval(), tok, eos


def generate(model, tok, eos: int, prompts: list[str], max_new: int = 160, batch: int = 64) -> list[str]:
    """Greedy continuations up to the first line break, batched, each
    batch stopping once every row has written one."""
    import torch
    backend = tok._tokenizer
    breaks = torch.tensor([i for t, i in backend.get_vocab().items() if "\n" in backend.decode([i])],
                          device="cuda")
    out = []
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    done = {}
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        enc = [[eos] + backend.encode(prompts[i], add_special_tokens=False).ids for i in idx]
        width = max(map(len, enc))
        ids = torch.full((len(enc), width), eos, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, seq in enumerate(enc):
            ids[row, width - len(seq):] = torch.tensor(seq)
            mask[row, width - len(seq):] = 1
        ids, mask = ids.cuda(), mask.cuda()
        made = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            o = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True)
            past, finished = o.past_key_values, torch.zeros(len(enc), dtype=torch.bool, device="cuda")
            nxt = o.logits[:, -1].argmax(-1)
            for _ in range(max_new):
                made.append(nxt)
                finished |= torch.isin(nxt, breaks) | (nxt == eos)
                if finished.all():
                    break
                mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
                pos = pos[:, -1:] + 1
                o = model(input_ids=nxt[:, None], attention_mask=mask, position_ids=pos,
                          past_key_values=past, use_cache=True)
                past, nxt = o.past_key_values, o.logits[:, -1].argmax(-1)
        rows = torch.stack(made, 1).cpu().tolist()
        for i, row in zip(idx, rows):
            if eos in row:
                row = row[:row.index(eos)]
            done[i] = backend.decode(row, skip_special_tokens=True).split("\n")[0]
    return [done[i] for i in range(len(prompts))]


def evaluate(args) -> None:
    from experiments.text_thinking.thinking import END, answer_of
    model, tok, eos = _loaded(args)
    recs = json.loads((SCRATCH / "test.json").read_text(encoding="utf-8"))
    items = []
    for r in recs:
        opening = "\n".join(r["opening"])
        for q in r["questions"]:
            if not q["steps"]:
                continue
            base = {"lang": r["lang"], "family": r["family"], "kind": r["kind"], "steps": q["steps"]}
            items.append(base | {"set": "seen", "prompt": f"{opening}\n> {q['q']}\n<", "gold": q["a"]})
            if "novel_q" in q:
                items.append(base | {"set": "novel", "prompt": f"{opening}\n> {q['novel_q']}\n<",
                                     "gold": q["novel_a"]})
    start = time.time()
    said = generate(model, tok, eos, [i["prompt"] for i in items])
    seconds = time.time() - start
    rows = []
    for item, s in zip(items, said):
        answer = answer_of(s)
        rows.append({k: v for k, v in item.items() if k != "prompt"} |
                    {"said": s.strip(), "right": answer == item["gold"], "thought": END in s,
                     "chars": len(s.strip())})
    (RESULTS / f"eval_{_name(args)}.json").write_text(json.dumps(
        {"arm": args.arm, "seed": args.seed, "seconds": round(seconds, 1), "rows": rows},
        ensure_ascii=False, indent=0), encoding="utf-8")
    for part in ("novel", "seen"):
        for n in (1, 2, 3):
            got = [r for r in rows if r["set"] == part and (r["steps"] == n if n < 3 else r["steps"] >= 3)]
            if got:
                print(f"{part} steps {n}{'+' if n == 3 else ''}: {sum(r['right'] for r in got) / len(got):.3f}"
                      f" of {len(got)}, thinks {sum(r['thought'] for r in got) / len(got):.2f}")
    print(f"{seconds:.0f} s")


def bench(args) -> None:
    from training import bench as tb
    from experiments.text_thinking.thinking import answer_of
    model, tok, eos = _loaded(args)
    asked = tb.items()
    start = time.time()
    said = generate(model, tok, eos, [i["prompt"] for i in asked], max_new=200)
    rows = tb.score(asked, [answer_of(s) for s in said])
    for row, s in zip(rows, said):
        row["raw"] = s
    totals = tb.totals(rows)
    (RESULTS / f"bench_{_name(args)}.json").write_text(json.dumps(
        {"arm": args.arm, "seed": args.seed, "seconds": round(time.time() - start, 1),
         "totals": totals, "rows": rows}, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"bench {totals['all']['passed']} of {totals['all']['total']}, {time.time() - start:.0f} s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("pool", "train", "eval", "bench"))
    ap.add_argument("base", nargs="?")
    ap.add_argument("--arm", choices=(*ARMS, "base"), default="direct")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=STEPS)
    args = ap.parse_args()
    {"pool": pool, "train": train, "eval": evaluate, "bench": bench}[args.what](args)


if __name__ == "__main__":
    main()
