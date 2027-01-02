"""One pass over cancellation records from a six-language release draw."""

import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from nsm import booking, booking_text, release
from nsm.core.realize import Language
from training import data

OUT = Path(__file__).parent


def cases():
    """Use one release draw for training. Extend each held set to 96 pairs per language."""
    from nsm import cancellation_release as c

    train, valid, probe, release_probe, long = {}, [], [], [], []
    for code in Language.available():
        items = []
        held = release.Held.of(Language.load(code))
        release.add_groups(items, c.groups(code, 0), held)
        train[code] = [i.text for i in items if release.split_of(i, held) == "train"]
        assert len(train[code]) == 252
        used = {t.split("\n< ")[0] for t in train[code]}
        for split, out in [("valid", valid), ("probe", probe)]:
            more = []
            for seed in range(30):
                for part, _, pair in c.groups(code, seed):
                    if split != part:
                        continue
                    prompts = {i.text.split("\n< ")[0] for i in pair}
                    if not prompts.isdisjoint(used):
                        continue
                    used.update(prompts)
                    more.append((code, [i.text for i in pair]))
                if seed == 0 and split == "probe":
                    release_probe.extend(more)
                if len(more) >= 96:
                    break
            assert len(more) >= 96
            out.extend(more[:96])
        needed = 96
        for seed in range(15):
            for pair in booking.pairs(seed, 320):
                if pair[0].split != "probe":
                    continue
                ns = [booking.play(p)[-1].free for p in pair[2]]
                if ns[0] == ns[1]:
                    continue
                q = booking_text.words(code)["free"][0]
                rows = booking_text.render(code, pair, seed)
                prompts = {body + "\n> " + q for body, _ in rows}
                if not prompts.isdisjoint(used):
                    continue
                used.update(prompts)
                assert all(booking_text.solve(code, body, q) == f"{n}." for (body, _), n in zip(rows, ns))
                long.append((code, [f"{body}\n> {q}\n< {n}." for (body, _), n in zip(rows, ns)]))
                needed -= 1
                if not needed:
                    break
            if not needed:
                break
        assert needed == 0
    assert len(release_probe) == 102
    return train, dict(valid=valid, probe=probe, release=release_probe, long=long)


def encode(tok, code, raw, split):
    return data.encode(tok, code, split, {t: "composed" for t in raw}, raw)


def held_batches(tok, groups, split):
    pairs = []
    for code in Language.available():
        raw = [text for lang, group in groups if lang == code for text in group]
        rows = encode(tok, code, raw, split)
        data.encode_variants(rows, tok, ["chat"])
        for i in range(0, len(rows), 2):
            seqs = []
            for rec in rows[i : i + 2]:
                ids, spans = data.variant(rec, tok, "chat")
                ((start, end, _),) = spans
                assert end - start == 3
                assert (
                    tok.decode(ids[start:end], skip_special_tokens=False)
                    == rec.text.split("\n< ")[1] + "<|end|>"
                )
                assert end + 1 <= 512
                seqs.append([data.eos_id(tok), *ids[:end]])
            pairs.append((code, seqs))
    pairs.sort(key=lambda t: (t[0], max(map(len, t[1]))))
    for k in range(0, len(pairs), 12):
        batch = pairs[k : k + 12]
        seqs = [s for _, a in batch for s in a]
        w = max(map(len, seqs))
        ids = torch.tensor([s + [0] * (w - len(s)) for s in seqs], device="cuda")
        at = torch.tensor([len(s) - 4 for s in seqs], device="cuda")
        yield ids, at, [c for c, _ in batch]


def predict(model, x, mask):
    """Apply the checkpoint's LM head only at the supervised token positions."""
    h = model.model(input_ids=x, use_cache=False).last_hidden_state
    return model.lm_head(h[mask]).float()


@torch.no_grad()
def score(model, batches):
    """All three tokens correct under causal teacher forcing means an exact greedy reply."""
    model.eval()
    flags = []
    langs = []
    for x, at, names in batches:
        pos = at[:, None] + torch.arange(3, device=x.device)
        row = torch.arange(len(x), device=x.device)[:, None]
        pred = predict(model, x, (row, pos)).argmax(-1)
        flags.append((pred == x[row, pos + 1]).reshape(-1, 2, 3))
        langs.extend(names)
    good = torch.cat(flags).cpu()
    correct = good.all(-1)
    whole = correct.all(-1)
    return dict(
        n=len(langs),
        digit=int(good[:, :, 0].sum()),
        exact=int(correct.sum()),
        whole=int(whole.sum()),
        by_language={code: int(whole[[c == code for c in langs]].sum()) for code in sorted(set(langs))},
    )


@torch.no_grad()
def decode_probe(model, batches):
    """Verify the release subset by generating from prompts with no answer tokens supplied."""
    model.eval()
    solved = 0
    for x, at, _ in batches:
        row = torch.arange(len(x), device=x.device)
        prompt = x.clone()
        prompt[torch.arange(x.size(1), device=x.device)[None, :] > at[:, None]] = 0
        correct = torch.ones(len(x), dtype=torch.bool, device=x.device)
        for offset in range(3):
            pos = at + offset
            token = predict(model, prompt, (row, pos)).argmax(-1)
            prompt[row, pos + 1] = token
            correct &= token == x[row, pos + 1]
        solved += int(correct.view(-1, 2).all(1).sum())
    return solved


def pack(tok, train, seed, shuffled):
    """Shuffle labels within each language before calling the standard chat packer."""
    records = []
    for code, texts in train.items():
        labels = [t.split("\n< ")[1] for t in texts]
        if shuffled:
            random.Random(f"{seed}/{code}").shuffle(labels)
        raw = [t.split("\n< ")[0] + "\n< " + a for t, a in zip(texts, labels)]
        records.extend(encode(tok, code, raw, "train"))
    records = data.mixed(data.fitting(data.training_sources(records, False), 512), {})
    x, _, mask = data.packed(records, 512, data.eos_id(tok), seed, 0, tok, {"chat": 1.0}, answer_only=True)
    assert len(records) == 1512 and int(mask.sum()) == 3 * len(records)
    return x.long().clamp_min(0).cuda(), mask.bool().cuda()


def run(folder, tok, train, held, seed):
    from training.model import load_model

    torch.manual_seed(seed)
    model = load_model(folder).cuda()
    inputs = pack(tok, train, seed, False)
    random_inputs = pack(tok, train, seed, True)
    assert torch.equal(inputs[1], random_inputs[1])
    assert torch.equal(inputs[0][~inputs[1]], random_inputs[0][~inputs[1]])
    result = {"seed": seed, "checkpoint": folder.parent.name, "rows": len(inputs[0])}

    def evaluate(model):
        metrics = {s: score(model, h) for s, h in held.items() if s != "valid"}
        if seed == 0:
            assert decode_probe(model, held["release"]) == metrics["release"]["whole"]
        return metrics

    result["base"] = evaluate(model)
    print("base", result["base"], flush=True)
    for arm, (xx, mm) in [("direct", inputs), ("shuffled", random_inputs)]:
        if arm == "shuffled":
            torch.manual_seed(seed)
            model = load_model(folder).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=0.0001, betas=(0.9, 0.95), weight_decay=0.1)
        check = []
        for step, (x, m) in enumerate(zip(xx.split(4), mm.split(4)), 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            take = m[:, 1:]
            logits = predict(model, x[:, :-1], take)
            loss = F.cross_entropy(logits, x[:, 1:][take])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 24 == 0 or step * 4 >= len(xx):
                check.append(dict(step=step, **score(model, held["valid"])))
                print(seed, arm, step, check[-1]["whole"], flush=True)
        result[arm] = dict(valid=check, **evaluate(model))
        print(arm, result[arm]["probe"], result[arm]["long"], flush=True)
        del opt, model
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    start = time.monotonic()
    folder = Path(sys.argv[1])
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    train, tests = cases()
    hashes = {
        s: hashlib.sha256(json.dumps(v).encode()).hexdigest() for s, v in dict(train=train, **tests).items()
    }
    print("draw", time.monotonic() - start, flush=True)
    held = {s: list(held_batches(tok, g, "valid" if s == "valid" else "probe")) for s, g in tests.items()}
    for arg in sys.argv[2:]:
        seed = int(arg)
        result = run(folder, tok, train, held, seed)
        result["inputs"] = hashes
        (OUT / f"adapt{seed}.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        print(seed, time.monotonic() - start, flush=True)
