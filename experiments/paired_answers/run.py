"""Paired losses on complete booking prompts, with a matched CPU decoder."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.paired_answers.examples import examples
from experiments.skill_unlock.run import GPT, BOS, EOS, PAD
from nsm.core.realize import Language


ARMS = ("base", "rank", "stable", "weighted", "joint", "shuffled")
STEPS, BATCH, HELD = 384, 4, 512
NO, YES, UNKNOWN = 3, 4, 5


def encode(sets):
    words = sorted({word for _, items in sets["train"] for prompt, _ in items for word in prompt.split()})
    vocab = {w: i + UNKNOWN + 1 for i, w in enumerate(words)}
    lang = Language.load("en")
    vocab.update({lang.answers["no"]: NO, lang.answers["yes"]: YES})

    def rows(groups):
        return [([BOS] + [vocab.get(w, UNKNOWN) for w in prompt.split()], NO + y)
                for _, items in groups for prompt, y in items]

    return {s: rows(g) for s, g in sets.items()}, max(vocab.values()) + 1


def batch(rows):
    # Right padding keeps the prompt positions independent of the other side.
    width = max(len(p) for p, _ in rows) + 2
    ids = torch.tensor([p + [y, EOS] + [PAD] * (width - len(p) - 2) for p, y in rows])
    return ids[:, :-1], ids[:, 1:], torch.tensor([len(p) - 1 for p, _ in rows])


def objective(logits, targets, at, arm):
    """Ordinary LM CE plus optional answer weighting and group losses."""
    row = torch.arange(len(at))
    ce = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none", ignore_index=PAD)
    extra = 7 if arm in ("weighted", "joint", "shuffled", "predict") else 0
    loss = ce.sum() + extra * ce[row, at].sum()
    if arm == "predict":
        # An extra supervised token before the visible reply.
        return (loss + extra * ce[row, at - 1].sum()) / (targets.ne(PAD).sum() + 2 * extra * len(at))
    # Group order is changed A/B, stable A/B. Rank a yes above a no.
    # Sign by the correct label so both rows can be stored in either order.
    gap = logits[row, at, YES] - logits[row, at, NO]
    signed = (gap * (2 * (targets[row, at] - NO) - 1)).reshape(-1, 4)
    left, right = signed[:, ::2], signed[:, 1::2]
    if arm == "shuffled":
        right = right.roll(1, dims=0)
    if arm in ("rank", "joint", "shuffled"):
        loss = loss + 2 * F.softplus(-left[:, 0] - right[:, 0]).sum()
    if arm in ("stable", "joint", "shuffled"):
        loss = loss + 2 * F.smooth_l1_loss(left[:, 1], right[:, 1], reduction="sum")
    return loss / (targets.ne(PAD).sum() + extra * len(at))


@torch.no_grad()
def measure(model, batches, predict=False):
    model.eval()
    exact, choices = [], []
    status_right = 0
    for x, target, at in batches:
        row = torch.arange(len(at))
        if predict:
            # Never pass the reference status into the model on the second pass.
            # Causal attention cannot see the status at position 'at' from 'at-1'.
            x = x.clone()
            x[row, at] = PAD
            inferred = model(x)[row, at - 1].argmax(-1)
            status_right += int((inferred == target[row, at - 1]).sum())
            x[row, at] = inferred
        logits = model(x)
        gold = target[row, at]
        token = logits[row, at]
        content = token.argmax(-1) == gold
        closed = logits[row, at + 1].argmax(-1) == EOS
        complete = content & closed
        if predict:
            complete &= (inferred != EOS) & (inferred != PAD) & (inferred != BOS)
        exact.append(complete.reshape(-1, 4))
        choices.append((token[:, NO:YES + 1].argmax(-1) + NO == gold).reshape(-1, 4))
    model.train()
    strict, binary = torch.cat(exact), torch.cat(choices)
    return dict(groups=len(strict), exact=int(strict.sum()), changed=int(strict[:, :2].all(1).sum()),
                **({"status_right": status_right} if predict else {}),
                stable=int(strict[:, 2:].all(1).sum()), both=int(strict.all(1).sum()),
                ranked=int(binary[:, :2].all(1).sum()))


def train(data, vocab, seed, arm, steps, interval):
    torch.manual_seed(seed)
    model = GPT(d=64, layers=2, heads=2, vocab=vocab, pos="rope")
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, betas=(0.9, 0.98))
    history = []
    for step, (x, y, at) in enumerate(data["train"], 1):
        loss = objective(model(x), y, at, arm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step % interval == 0 or step == steps:
            history.append(dict(step=step, **measure(model, data["valid"], arm == "predict")))
    return dict(valid=history, probe=measure(model, data["probe"], arm == "predict"))


def prepare(sets):
    rows, vocab = encode(sets)
    data = {}
    for split, recs in rows.items():
        size = BATCH * 4 if split == "train" else 64
        data[split] = [batch(recs[i:i + size]) for i in range(0, len(recs), size)]
    return data, vocab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    steps, held = (3, 8) if args.smoke else (STEPS, HELD)
    if args.inputs:
        sets = json.loads(args.inputs.read_text(encoding="utf-8"))
    else:
        sets = examples(steps, BATCH, args.seed, held)
    assert {s: len(g) for s, g in sets.items()} == dict(train=BATCH * steps, valid=held, probe=held)
    hashes = {s: hashlib.sha256(json.dumps(g).encode()).hexdigest() for s, g in sets.items()}
    data, vocab = prepare(sets)
    results = {}
    report = dict(seed=args.seed, steps=steps, batch=BATCH, inputs=hashes, vocab=vocab,
                  torch=str(torch.__version__), results=results)
    for arm in ARMS:
        start = time.monotonic()
        result = train(data, vocab, args.seed, arm, steps, 96)
        if arm == "base" and args.seed == 0:
            assert train(data, vocab, args.seed, arm, steps, 96) == result
        results[arm] = result
        print(args.seed, arm, round(time.monotonic() - start, 1), result["probe"], flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
