"""Control entity order and withheld size combinations in cancellations."""

import hashlib
import itertools
import json
import random
import sys
import time
import torch
from torch.nn import functional as F

from experiments.paired_answers.changes import WORDS, OUT
from experiments.paired_answers import counts
from experiments.skill_unlock.run import GPT, BOS, EOS, PAD
from nsm import booking_text as bt
from nsm.core.contrast import binding
from nsm.core.contrast.world import Family


def sets(seed):
    people = bt._people("en")
    lang = bt.words("en")
    out = {}
    for s, n in [("train", 3072), ("valid", 512), ("probe", 512)]:
        rng = random.Random(f'roles/{s}/{seed if s=="train" else 0}')
        names = [
            (a, b)
            for a, b in itertools.combinations(binding.cast(), 2)
            if Family(("binding", a, b), {}, ()).split == s
        ]
        shapes = [
            (a, b, i)
            for a, b, i in itertools.product(range(2, 6), range(2, 6), range(len(WORDS["full"])))
            if Family(("cancel", *sorted((a, b)), i), {}, ()).split == s
        ]
        choices = list(
            itertools.product(shapes, WORDS["pending"], WORDS["confirmed"], lang["withdraw"], WORDS["ask"])
        )
        rng.shuffle(choices)
        assert len(choices) >= n
        groups = []
        for (u, v, i), wait, book, cancel, ask in choices[:n]:
            p, q = rng.choice(names)
            if rng.randrange(2):
                p, q = q, p
            cast = [people[p], people[q]]
            group = []
            for confirmed in (0, 1):
                lines = [WORDS["full"][i]]
                for j, k in enumerate((u, v)):
                    lines.append(
                        (book if j == confirmed else wait).format(**cast[j], space=lang["space"][k - 1])
                    )
                for j, k in enumerate((u, v)):
                    text = "\n".join([*lines, cancel.format(**cast[j]), "> " + ask, "<"])
                    group.append((text, str(k if j == confirmed else 0) + "."))
            groups.append(([p["name"] for p in cast], group))
        out[s] = groups
    return out


def tokens(text, names, arm):
    if arm == "plain":
        return text.split()
    words = text.replace("'s", " 's").split()
    if arm in ("local", "same_vocab"):
        labels = dict(zip(names, ("GuestA", "GuestB")))
        words = [labels.get(w, w) for w in words]
    return words


def prepare(data, arm, seed, device):
    shuffle = arm == "random" or arm.endswith("_random")
    arm = "split" if arm == "random" else arm.removesuffix("_random")
    sets = {
        s: [[(tokens(text, names, arm), a) for text, a in g] for names, g in rows] for s, rows in data.items()
    }
    keys = [set(tuple(t) for g in rows for t, a in g) for rows in sets.values()]
    assert all(not a & b for a, b in itertools.combinations(keys, 2))
    words = {w for g in sets["train"] for t, a in g for w in t}
    if arm == "same_vocab":
        # Use the same token IDs, vocabulary size and initial weights as split.
        words = {w for names, g in data["train"] for text, _ in g for w in tokens(text, names, "split")}
    vocab = {w: i + 4 for i, w in enumerate(["0.", "2.", "3.", "4.", "5.", *sorted(words)])}
    size = len(vocab) + 4
    if arm == "same_vocab":
        first, second = sorted({n for names, _ in data["train"] for n in names})[:2]
        vocab.update(GuestA=vocab[first], GuestB=vocab[second])
    result = {}
    for s, groups in sets.items():
        rows = [
            [[BOS] + [vocab.get(w, 3) for w in t] + [vocab[a], EOS] for t, a in group] for group in groups
        ]
        if shuffle and s == "train":
            y = [seq[-2] for g in rows for seq in g]
            random.Random(seed).shuffle(y)
            for g in rows:
                for seq in g:
                    seq[-2] = y.pop()
        result[s] = list(counts.batches(rows, 2 if s == "train" else 32, device))
    return result, size


@torch.no_grad()
def score(model, batches):
    ok = []
    for x, y, at in batches:
        row = torch.arange(len(x), device=x.device)
        pred = model(x).argmax(-1)
        ok.append(((pred[row, at] == y[row, at]) & (pred[row, at + 1] == EOS)).reshape(-1, 4))
    t = torch.cat(ok).cpu()
    return dict(
        exact=int(t.sum()),
        booked=int(t[:, [0, 3]].sum()),
        waiting=int(t[:, [1, 2]].sum()),
        whole=int(t.all(1).sum()),
    )


def train(data, arm, seed, device):
    batch, vocab = prepare(data, arm, seed, device)
    torch.manual_seed(seed)
    model = GPT(d=64, layers=2, heads=2, vocab=vocab, pos="rope").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, betas=(0.9, 0.98))
    out = []
    for step, (x, y, at) in enumerate(batch["train"], 1):
        row = torch.arange(len(y), device=device)
        logits = model(x)
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=PAD, reduction="none").view_as(y)
        loss = (ce.sum() + 7 * ce[row, at].sum()) / (y.ne(PAD).sum() + 7 * len(x))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 256 == 0:
            out.append(dict(step=step, **score(model, batch["valid"])))
    return dict(valid=out, probe=score(model, batch["probe"]))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for arg in sys.argv[1:]:
        seed = int(arg)
        data = sets(seed)
        result = {
            "seed": seed,
            "inputs": {s: hashlib.sha256(json.dumps(g).encode()).hexdigest() for s, g in data.items()},
            "results": {},
        }
        for arm in ["plain", "split", "local", "random", "local_random", "same_vocab", "same_vocab_random"]:
            t = time.monotonic()
            stats = train(data, arm, seed, "cuda")
            print(seed, arm, round(time.monotonic() - t, 1), stats["probe"], flush=True)
            result["results"][arm] = stats
            (OUT / f"bind{seed}.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
            )
