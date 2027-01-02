"""Does withdrawing a group release seats? Isolate status and name binding."""

import hashlib
import itertools
import json
import random
import sys
import time
from collections import defaultdict
from functools import cache
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.paired_answers import counts
from experiments.skill_unlock.run import GPT, BOS, EOS, PAD
from nsm import booking_text as bt
from nsm.core import yamlio
from nsm.core.contrast import binding
from nsm.core.contrast.world import Family

OUT = Path(__file__).parent
WORDS = yamlio.loads((OUT / "changes.yaml").read_text("utf8"))[0]


@cache
def keys(width):
    """Keep (person, size) or an unordered pair of people together."""
    by = defaultdict(list)
    for ids in itertools.combinations(binding.cast(), width):
        for sizes in itertools.product(range(2, 6), repeat=width):
            key = ("binding", *ids) if width == 2 else ("withdrawal", *ids, *sizes)
            by[Family(key, {}, ()).split].append(tuple(zip(ids, sizes)))
    return by


def draw(width, split, n, seed):
    """Flip the confirmed group, then query each possible withdrawing group."""
    pool = keys(width)[split]
    rng = random.Random(f'change/{width}/{split}/{seed if split=="train" else 0}')
    base = bt.words("en")
    available = bt._people("en")
    seen = set()
    rows = []
    for _ in range(n * 50):
        cast = list(rng.choice(pool))
        rng.shuffle(cast)
        intro = rng.choice(WORDS["full"])
        forms = [rng.choice(WORDS[k]) for k in ("pending", "confirmed")]
        cancel = rng.choice(base["withdraw"])
        question = rng.choice(WORDS["ask"])
        group = []
        for confirmed in (0, 1):
            lines = [intro]
            for i, (p, num) in enumerate(cast):
                form = forms[1] if i == confirmed else forms[0]
                lines.append(form.format(**available[p], space=base["space"][num - 1]))
            for i, (p, num) in enumerate(cast):
                text = "\n".join([*lines, cancel.format(**available[p])])
                group.append((text, question, str(num if i == confirmed else 0) + "."))
        ids = {(a, q) for a, q, y in group}
        assert len(ids) == 2 * width
        if ids & seen:
            continue
        seen.update(ids)
        rows.append(group)
        if len(rows) == n:
            return rows
    raise ValueError("not enough cases")


def short(seed):
    return {
        s: {"one": draw(1, s, n, seed), "two": draw(2, s, n, seed)}
        for s, n in [("train", 1536), ("valid", 512), ("probe", 512)]
    }


def stories(seed):
    """Keep the original turns and add count targets wherever the edit changes them."""
    groups = counts.groups(seed)
    data = {}
    for s, items in groups.items():
        data[s] = []
        for left, right in items:
            changed = left[3] != right[3]
            if s != "train" and not changed:
                continue
            turns = (1, 2, 3) if changed else (1, 2)
            data[s].append([(side[0], *side[t]) for t in turns for side in (left, right)])
    return data


def prepare(seed, device):
    data = short(seed)
    old = stories(seed)
    for s, g in old.items():
        data[s]["long"] = g
    digests = {s: hashlib.sha256(json.dumps(g).encode()).hexdigest() for s, g in data.items()}
    texts = [{(p, q) for groups in g.values() for grp in groups for p, q, _ in grp} for g in data.values()]
    assert all(not a & b for a, b in itertools.combinations(texts, 2))
    words = sorted(
        {
            w
            for groups in data["train"].values()
            for group in groups
            for p, q, y in group
            for w in (p + " > " + q + " <").split()
        }
    )
    labels = ["Yes.", "No.", *[f"{i}." for i in range(10)]]
    vocab = {w: i + 4 for i, w in enumerate(labels + words)}

    def encode(p, q, y):
        return [BOS] + [vocab.get(w, 3) for w in (p + " > " + q + " <").split()] + [vocab[y], EOS]

    packed = {s: {k: [[encode(*row) for row in g] for g in v] for k, v in d.items()} for s, d in data.items()}
    shortrows = [a + b for a, b in zip(packed["train"]["one"], packed["train"]["two"], strict=True)]
    extra = [seq[-2] for g in shortrows for seq in g]
    random.Random(seed).shuffle(extra)
    shuffled = [[seq[:-2] + [extra.pop(), EOS] for seq in g] for g in shortrows]
    train = {
        name: list(counts.batches(items, 2, device))
        for name, items in [("old", packed["train"]["long"]), ("new", shortrows), ("shuffled", shuffled)]
    }
    test = {
        s: {k: (len(v), len(v[0]), list(counts.batches(v, 12, device))) for k, v in packed[s].items()}
        for s in ("valid", "probe")
    }
    return train, test, len(vocab) + 4, digests


@torch.no_grad()
def measure(model, tests):
    result = {}
    for name, (n, width, batches) in tests.items():
        ok = []
        for x, y, at in batches:
            row = torch.arange(len(x), device=x.device)
            p = model(x).argmax(-1)
            ok.append(((p[row, at] == y[row, at]) & (p[row, at + 1] == EOS)).reshape(-1, width))
        correct = torch.cat(ok).cpu()
        if name == "long":
            result["original"] = dict(
                groups=n, exact=int(correct[:, :4].sum()), whole=int(correct[:, :4].all(1).sum())
            )
            correct = correct[:, 4:]
        result[name] = dict(groups=n, exact=int(correct.sum()), whole=int(correct.all(1).sum()))
    return result


def train(seed, base_batches, tests, vocab, device, extra_batches=None):
    torch.manual_seed(seed)
    model = GPT(d=64, layers=2, heads=2, vocab=vocab, pos="rope").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, betas=(0.9, 0.98))
    out = []

    def loss(batch):
        x, y, at = batch
        pred = model(x)
        row = torch.arange(len(y), device=device)
        ce = F.cross_entropy(pred.flatten(0, 1), y.flatten(), ignore_index=PAD, reduction="none").view_as(y)
        return ce.sum() + 7 * ce[row, at].sum(), y.ne(PAD).sum() + 7 * len(x)

    for step, base in enumerate(base_batches, 1):
        a, b = loss(base)
        if extra_batches is not None:
            c, d = loss(extra_batches[step - 1])
            a, b = a + c, b + d
        opt.zero_grad(set_to_none=True)
        (a / b).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 192 == 0:
            out.append(dict(step=step, **measure(model, tests["valid"])))
    return dict(valid=out, probe=measure(model, tests["probe"]))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = "cuda"
    for arg in sys.argv[1:]:
        seed = int(arg)
        batches, tests, vocab, hashes = prepare(seed, device)
        result = {"seed": seed, "inputs": hashes, "vocab": vocab, "results": {}}
        for arm in ["new", "old", "shuffled"] + (["new"] if seed == 0 else []):
            t = time.monotonic()
            extra = None if arm == "old" else batches[arm]
            stats = train(seed, batches["old"], tests, vocab, device, extra)
            print(seed, arm, round(time.monotonic() - t, 1), stats["probe"], flush=True)
            if arm in result["results"]:
                assert stats == result["results"][arm]
            result["results"][arm] = stats
            (OUT / f"change{seed}.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
            )
        del batches, tests, extra
