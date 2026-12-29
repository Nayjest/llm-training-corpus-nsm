"""Short local access-only continuations of a final checkpoint. Weights stay in memory."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import time

import torch
from tokenizers import Tokenizer
from torch.nn.functional import cross_entropy

from nsm.chat import messages_of
from nsm.core import access
from nsm.core.access.questions import queries
from nsm.core.realize import Language
from training.common import EOS, END
from training.data import chat_prompt
from training.model import load_model
from .mix import ROOT, inputs, schedules, token_budget, EPOCHS

BATCH = 72
RATE = 0.00006


def tests(code, split, fixed, old):
    """Fixed test across arms. No prompt from the access training pool."""
    seen = {r.prompt for r in split["train"]}
    groups = defaultdict(list)
    for r in split["valid"]:
        if r.op in ("list", "example", "apply"):
            continue  # open answers
        groups["valid_" + r.op].append(r.key)
    # Require one generated binding for the alternative prompt, with the
    # same fact and answer in train. Check old train lines for exact matches.
    old_text = {
        line.removeprefix("> ")
        for line in (old / code / "train.txt").read_text(encoding="utf-8").splitlines()
    }
    initial = {r.key for r in fixed}
    known = {(r.op, r.facts, r.answer): r for r in split["train"]}
    db = access.inventory(Language.load(code))
    alts = defaultdict(set)
    for q in queries(db, 1):
        if q.prompt not in seen and q.op in {
            "quantity",
            "multiply",
            "opposite",
            "opposite_back",
            "synonym",
            "synonym_back",
            "next",
            "previous",
            "recognize",
            "whole",
            "function",
            "property",
            "class",
            "date",
            "infer",
            "reverse",
            "part",
            "select",
        }:
            alts[q.prompt].add((q.op, tuple(f.key for f in q.facts), access.solve(db, q)))
    candidates = []
    for p, answers in alts.items():
        if len(answers) != 1:
            continue
        key = next(iter(answers))
        if key in known:
            r = known[key]
            label = "recognize" if r.op == "recognize" else "relation"
            candidates.append((label + ("_fixed" if r.key in initial else "_extra"), p, r.answer))
    rng = random.Random(7731)
    rng.shuffle(candidates)
    for label, p, a in candidates:
        if len(groups[label]) < 640 and p not in old_text:
            groups[label].append((p, a))
    # Retention check on first questions from the source checkpoint's validation file.
    texts = (old / code / "valid.txt").read_text(encoding="utf-8").strip().split("\n\n")
    rng.shuffle(texts)
    for text in texts:
        turns = messages_of(text)
        if turns and turns[0]["content"] not in seen:
            groups["original"].append((turns[0]["content"], turns[1]["content"]))
            if len(groups["original"]) == 640:
                break
    return groups


def encode(tok, pairs):
    pairs = sorted(set(pairs))
    eos = tok.token_to_id(EOS)
    pp = tok.encode_batch(
        [chat_prompt([dict(role="user", content=p)]) for p, a in pairs], add_special_tokens=False
    )
    aa = tok.encode_batch([a + END for p, a in pairs], add_special_tokens=False)
    return {
        key: ([eos] + p.ids + a.ids[:-1], [-100] * len(p.ids) + a.ids) for key, p, a in zip(pairs, pp, aa)
    }


def batches(keys, index, rng=None, steps=None):
    rows = [index[k] for k in keys]
    if rng:
        rng.shuffle(rows)
    rows.sort(key=lambda t: len(t[0]) // 8)
    if steps:
        cuts = [i * len(rows) // steps for i in range(steps + 1)]
        chunks = [rows[a:b] for a, b in zip(cuts, cuts[1:])]
    else:
        chunks = [rows[i : i + BATCH] for i in range(0, len(rows), BATCH)]
    if rng:
        rng.shuffle(chunks)
    for chunk in chunks:
        n = max(len(x) for x, y in chunk)
        if n > 512:
            raise ValueError(f"prompt over context: {n}")
        x = torch.tensor([x + [0] * (n - len(x)) for x, y in chunk], device="cuda")
        y = torch.tensor([y + [-100] * (n - len(y)) for x, y in chunk], device="cuda")
        yield x, y


@torch.no_grad()
def score(model, groups):
    model.eval()
    out = {}
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for label, batches_ in groups.items():
            right = torch.zeros((), device="cuda", dtype=torch.int)
            count = 0
            for x, y in batches_:
                pred = model(input_ids=x, use_cache=False).logits.argmax(-1)
                right += ((pred == y) | (y == -100)).all(dim=1).sum()
                count += len(x)
            out[label] = [right.item(), count]
    return out


def train(model, plan, index, seed, groups, until):
    opt = torch.optim.AdamW(model.parameters(), lr=RATE, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    steps = 55  # 3,960 records in the fixed arm, 72 records per batch
    total = steps * len(plan)
    rng = random.Random(seed)
    prev = time.perf_counter()
    step = tokens = answers = 0
    scores = {}
    for epoch, rows in enumerate(plan[:until], 1):
        model.train()
        keys = [r.key for r in rows]
        tokens += sum(len(index[k][0]) for k in keys)
        answers += sum(sum(t != -100 for t in index[k][1]) for k in keys)
        for x, y in batches(keys, index, rng, steps):
            step += 1
            opt.param_groups[0]["lr"] = RATE * min(1.0, step / 20, (total - step + 1) / (total * 0.2))
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                hidden = model.model(input_ids=x, use_cache=False).last_hidden_state
                active = y != -100
                loss = cross_entropy(model.lm_head(hidden[active]), y[active])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        if epoch in (1, 5, EPOCHS):
            scores[epoch] = score(model, groups)
        print(
            epoch,
            step,
            round(time.perf_counter() - prev, 1),
            round(loss.item(), 3),
            scores.get(epoch, ""),
            flush=True,
        )
    return dict(
        steps=step, rows=sum(map(len, plan[:until])), tokens=tokens, answer_tokens=answers, scores=scores
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("datasets", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--until",
        type=int,
        choices=[5, EPOCHS],
        default=EPOCHS,
        help="truncate at the 275-step check without altering decay",
    )
    parser.add_argument(
        "--arms", nargs="+", choices=("fixed", "balanced", "full", "guarded"), default=["fixed", "balanced"]
    )
    args = parser.parse_args()
    code = "uk"
    torch.manual_seed(args.seed)
    fixed, split = inputs(code)
    plans = schedules(code, fixed, split["train"], args.seed)
    print(
        "prepared schedules",
        Counter({k: len(set(r.key for batch in p for r in batch)) for k, p in plans.items()}),
        flush=True,
    )
    test = tests(code, split, fixed, args.datasets)
    test_prompts = {prompt for group in test.values() for prompt, _ in group}
    if test_prompts.intersection(r.prompt for r in split["train"]):
        raise ValueError("evaluation prompt in access train")
    print("prepared tests", {k: len(v) for k, v in test.items()}, flush=True)
    tok = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    index = encode(tok, [r.key for r in split["train"]] + [k for items in test.values() for k in items])
    if "guarded" in args.arms:
        held = {r.prompt for part in ("valid", "probe") for r in split[part]}
        sizes = {r.key: len(index[r.key][0]) for r in split["train"]}
        plans["guarded"] = list(token_budget(fixed, plans["balanced"], held, sizes))
    groups = {label: list(batches(keys, index)) for label, keys in test.items()}
    result = dict(
        checkpoint=args.checkpoint.parent.name, seed=args.seed, batch=BATCH, peak_lr=RATE, until=args.until
    )
    path = ROOT / f"pilot-{args.seed}-{'-'.join(args.arms)}.json"
    if path.exists():
        raise FileExistsError(path)
    for arm in args.arms:
        print(arm, flush=True)
        model = load_model(args.checkpoint).cuda()
        if "base" not in result:
            result["base"] = score(model, groups)
            print(result["base"], flush=True)
        result[arm] = train(model, plans[arm], index, args.seed, groups, args.until)
        del model
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
