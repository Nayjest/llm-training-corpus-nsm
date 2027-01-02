"""Compare paired seat counts with a repeat and a scrambled control."""

import json
import random
import time
import sys
import hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
from experiments.skill_unlock.run import GPT, BOS, EOS, PAD

from nsm import booking, booking_text as bt

OUT = Path(__file__).parent


def sample(seed):
    groups = []
    for pair in booking.pairs(seed, 320):
        family, axis, plans, (_, control) = pair
        rows = bt.render("en", pair, seed)
        bt.check("en", rows)
        free = bt.words("en")["free"]
        q = (
            rows[0][1][1][0]
            if control[0] == "free"
            else random.Random("vacancies/" + bt.cast("en", pair, seed)[1]).choice(free)
        )
        c = [(q, str(booking.play(p)[-1].free) + ".") for p in plans]
        assert all(bt.solve("en", body, q) == a for (body, _), (_, a) in zip(rows, c))
        groups.append([family.split, family.id, axis, [[body, *qs, qa] for (body, qs), qa in zip(rows, c)]])
    return groups


def groups(seed, draw=sample):
    held = {s: [] for s in ("valid", "probe")}
    train = []
    used = set()
    owner = {}
    for ids, is_train in [
        (range(10000, 10026), False),
        (range(20000 + 1000 * seed, 20007 + 1000 * seed), True),
    ]:
        for i in ids:
            for s, k, _, rows in draw(i):
                assert owner.setdefault(k, s) == s
                if (s == "train") != is_train:
                    continue
                names = {row[0] for row in rows}
                if names & used:
                    continue
                used.update(names)
                if is_train:
                    train.append(rows)
                else:
                    held[s].append(rows)
    assert len(train) >= 1536
    assert all(len(v) >= 768 for v in held.values())
    random.Random(seed).shuffle(train)
    return dict(train=train[:1536], **{s: v[:768] for s, v in held.items()})


def setup(sets):
    labels = ["Yes.", "No.", *[f"{i}." for i in range(10)]]
    words = sorted(
        {
            w
            for rows in sets["train"]
            for body, *qs in rows
            for text in [body] + [q for q, a in qs]
            for w in text.split()
        }
    )
    vocab = {w: i + 4 for i, w in enumerate([">", "<", *labels, *words])}

    def pack(row, turn):
        body = row[0]
        q, a = row[turn]
        return [BOS] + [vocab.get(w, 3) for w in (body + " > " + q + " <").split()] + [vocab[a], EOS]

    def make(rows):
        return [[pack(row, j) for row in rows] for j in (1, 2, 3)]

    return {s: [make(rows) for rows in g] for s, g in sets.items()}, max(vocab.values()) + 1


def mix(groups, seed, arm):
    """Match the number of records. Only the added and shuffled arms also match every prompt."""
    extra = [seq[-2] for a, b, c in groups if c[0][-2] != c[1][-2] for seq in c]
    random.Random(seed).shuffle(extra)
    result = []
    for a, b, c in groups:
        items = a + b
        if c[0][-2] != c[1][-2]:
            if arm == "added":
                items = items + c
            elif arm == "shuffled":
                items = items + [seq[:-2] + [extra.pop(), EOS] for seq in c]
            elif arm == "repeat":
                items = items + (a if len(result) % 2 == 0 else b)
        result.append(items)
    return result


def batches(groups, n, device):
    for start in range(0, len(groups), n):
        seqs = [s for g in groups[start : start + n] for s in g]
        width = max(map(len, seqs))
        ids = torch.tensor([s + [PAD] * (width - len(s)) for s in seqs], device=device)
        at = torch.tensor([len(s) - 3 for s in seqs], device=device)
        yield ids[:, :-1], ids[:, 1:], at


@torch.no_grad()
def score(model, test):
    flags = []
    for x, y, at in test:
        row = torch.arange(len(x), device=x.device)
        pred = model(x).argmax(-1)
        flags.append(((pred[row, at] == y[row, at]) & (pred[row, at + 1] == EOS)).reshape(-1, 6))
    t = torch.cat(flags).cpu()
    return dict(
        original=int(t[:, :4].sum()),
        four=int(t[:, :4].all(1).sum()),
        count=int(t[:, 4:].sum()),
        pair=int(t[:, 4:].all(1).sum()),
    )


def evaluate(model, held):
    return {k: dict(n=n, **score(model, v)) for k, (n, v) in held.items()}


def train(groups, tests, vocab, seed, arm, device):
    torch.manual_seed(seed)
    model = GPT(d=64, layers=2, heads=2, vocab=vocab, pos="rope").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, betas=(0.9, 0.98))
    out = []
    rows = mix(groups, seed, arm)
    for step, (x, y, at) in enumerate(batches(rows, 2, device), 1):
        logits = model(x)
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=PAD, reduction="none").view_as(y)
        row = torch.arange(len(x), device=device)
        loss = (ce.sum() + 7 * ce[row, at].sum()) / (y.ne(PAD).sum() + 7 * len(x))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 192 == 0:
            out.append(dict(step=step, **evaluate(model, tests["valid"])))
    return dict(
        train_rows=sum(map(len, rows)),
        targets=sum(len(s) - 1 for g in rows for s in g),
        valid=out,
        probe=evaluate(model, tests["probe"]),
    )


def zero_baseline(groups):
    """The score available from replying 0. to every count question."""
    pairs = [(left[3][1], right[3][1]) for left, right in groups if left[3] != right[3]]
    return dict(n=len(pairs), count=sum(a == "0." for pair in pairs for a in pair), pair=0)


def run(seed, arms, device):
    data = groups(seed)
    report = dict(
        seed=seed,
        device=device,
        inputs={s: hashlib.sha256(json.dumps(g).encode()).hexdigest() for s, g in data.items()},
        zero=zero_baseline(data["probe"]),
        results={},
    )
    sets, vocab = setup(data)
    tests = {}
    for s in ("valid", "probe"):
        tests[s] = {}
        for name, change in [("changed", True), ("stable", False)]:
            parts = [
                a + b + c for a, b, c in sets[s] if (c[0][-2] != c[1][-2]) == change and (change or b == c)
            ]
            tests[s][name] = (len(parts), list(batches(parts, 16, device)))
    for arm in arms:
        start = time.monotonic()
        stats = train(sets["train"], tests, vocab, seed, arm, device)
        if arm in report["results"]:
            assert report["results"][arm] == stats
        report["results"][arm] = stats
        print(seed, arm, round(time.monotonic() - start, 1), stats["probe"], flush=True)
        (OUT / f"counts{seed}.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for seed in map(int, sys.argv[1:]):
        run(seed, ["repeat", "added", "shuffled"] + (["added"] if seed == 0 else []), device)
