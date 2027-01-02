"""Training-only supervision from the waiting list after each narrated step."""

import json
import random
import time
import sys
import hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
from nsm import booking_text as bt, booking
from experiments.paired_answers import run as r
from experiments.paired_answers.examples import examples


def ledger(body):
    """One label at the last word of each event line. A double request shares a line."""
    opening, rules, *rest = body.splitlines()
    state = booking.State(bt._read("en", ["opening"], opening)[1]["space"])
    strict = any(rules.endswith(rule) for rule in bt.words("en")["strict"])
    ids = {}
    at = len((opening + " " + rules).split())
    result = []
    for line in rest:
        kind, params = bt._read(
            "en", ["dual", "begin", "apply", "withdraw", "reduce", "release", "extra"], line
        )
        name = params.get("name", params.get("gen"))
        actions = [(kind, name, params.get("space", params.get("amount", 0)))]
        if kind in ("begin", "dual", "extra"):
            actions = [("apply", name, params["space"])]
        if kind in ("dual", "extra"):
            actions.append(("apply", params.get("next", params.get("other")), params["more"]))
        for op, who, count in actions:
            person = -1 if who is None else ids.setdefault(who, len(ids))
            state = state.advance(booking.Event(op, person, count), strict)
        at += len(line.split())
        result.append((at, state.free, len(state.wait)))
    return result


def pack(sets, seed, device):
    data, vocab = r.prepare(sets)
    rng = random.Random(seed)
    aux = []
    for _, group in sets["train"]:
        a, b = [ledger(p.split("\n> ")[0]) for p, _ in group[:2]]
        aux.extend((a, b, a, b))
    values = [(f, w) for steps in aux for pos, f, w in steps]
    rng.shuffle(values)
    batches = []
    for i, (x, y, at) in enumerate(data["train"]):
        count = len(x)
        rows = [
            (j, k, f, w, *values.pop())
            for j, steps in enumerate(aux[i * count : (i + 1) * count])
            for k, f, w in steps
        ]
        batches.append(tuple(a.to(device) for a in (x, y, at, torch.tensor(rows).T)))
    assert not values
    return batches, {s: [tuple(a.to(device) for a in b) for b in data[s]] for s in ("valid", "probe")}, vocab


@torch.no_grad()
def score(model, batches):
    exact = []
    for x, y, at in batches:
        row = torch.arange(len(x), device=x.device)
        pred = model(x).argmax(-1)
        exact.append(((pred[row, at] == y[row, at]) & (pred[row, at + 1] == r.EOS)).reshape(-1, 4))
    t = torch.cat(exact).cpu()
    return dict(
        exact=int(t.sum()),
        changed=int(t[:, :2].all(1).sum()),
        stable=int(t[:, 2:].all(1).sum()),
        both=int(t.all(1).sum()),
    )


def train(data, seed, arm, device):
    batches, tests, vocab = data
    torch.manual_seed(seed)
    model = r.GPT(d=64, layers=2, heads=2, vocab=vocab, pos="rope").to(device)
    head = torch.nn.Linear(64, 20).to(device)
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=0.003, betas=(0.9, 0.98))
    out = []
    for step, (x, y, at, states) in enumerate(batches, 1):
        a = model.tok(x)
        for block in model.blocks:
            a = block(a)
        h = model.ln(a)
        logits = model.head(h)
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=r.PAD, reduction="none").view_as(
            y
        )
        row = torch.arange(len(x), device=device)
        loss = ce.sum() + 7 * ce[row, at].sum()
        weights = y.ne(r.PAD).sum() + 7 * len(x)
        if arm != "base":
            i, j, free, wait, fake_free, fake_wait = states
            if arm == "shuffled":
                free, wait = fake_free, fake_wait
            scores = head(h[i, j])
            loss = (
                loss
                + F.cross_entropy(scores[:, :14], free, reduction="sum")
                + F.cross_entropy(scores[:, 14:], wait, reduction="sum")
            )
            weights = weights + 2 * len(i)
        opt.zero_grad(set_to_none=True)
        (loss / weights).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 96 == 0:
            out.append(dict(step=step, **score(model, tests["valid"])))
    return dict(valid=out, probe=score(model, tests["probe"]))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = "cuda"
    for seed in map(int, sys.argv[1:]):
        sets = examples(r.STEPS, r.BATCH, seed, r.HELD)
        expected = json.loads(Path(__file__).with_name(f"seed{seed}.json").read_bytes())["inputs"]
        assert {k: hashlib.sha256(json.dumps(g).encode()).hexdigest() for k, g in sets.items()} == expected
        data = pack(sets, seed, device)
        result = {}
        for arm in ["base", "ledger", "shuffled"] + (["ledger"] if seed == 0 else []):
            start = time.monotonic()
            stats = train(data, seed, arm, device)
            if arm in result:
                assert result[arm] == stats
            result[arm] = stats
            print(seed, arm, round(time.monotonic() - start, 1), stats, flush=True)
            Path(__file__).with_name(f"ledger{seed}.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
            )
        del data
