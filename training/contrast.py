"""Reserve whole contrast families inside the existing chat replay budget."""
from collections import Counter, defaultdict
from contextlib import nullcontext
import hashlib
import json
import random

import torch

from nsm.core.contrast import DOMAINS, journal, stream
from nsm.core.contrast.surface import CODES
from training import access, access_pool, common, data


def rotation(cfg, seed, tok, stats):
    """Reproduce epoch_records(last) for the CPU audit of this fixed-epoch profile."""
    settings = cfg["data"]
    pins = access_pool.pins(settings)
    epochs = cfg["train"]["epochs"]
    stats["access_rotation"] = {}

    def replay(code, fit):
        if code not in pins:
            return fit, []
        path = f"{code}/records.yaml"
        if common.sha256(common.DATASETS / path) != common.stats()["sha256"][path]:
            raise ValueError(f"{code}: release metadata mismatch")
        types = data.types(code)
        for r in fit:
            r.type = types.get(r.text.strip("\n"), "")
        del types
        source = access.Rotation(code, pins[code], fit, tok, cfg["model"]["context"],
                                 seed, settings.get("layouts"))
        last = source.epoch(epochs-1)
        stats["access_rotation"][code] = source.report(epochs)
        return [r for r in fit if r.type != "access"], last
    return replay


def options(chat, languages, smoke=False):
    if "contrast" not in chat:
        return None
    d = dict(chat["contrast"])
    if (not chat.get("enabled") or not languages or set(languages)-set(CODES)
            or len(set(languages)) != len(languages)):
        raise ValueError("chat.contrast requires chat.enabled and distinct supported languages")
    if (set(d) != {"each", "journal", "max_share", "tokens"}
            or any(type(d[k]) is not int or d[k] < 0 for k in ("each", "journal", "tokens"))
            or not d["tokens"] or type(d["max_share"]) not in (int, float)
            or not 0 < d["max_share"] <= 1):
        raise ValueError(f"invalid chat.contrast budget: {d}")
    if smoke:
        d.update(each=min(d["each"], 1), journal=0, smoke=True)
    return d


def encode(batch, tok):
    recs = [data.Record(c.code, "train", i, c.text, [], []) for i, c in enumerate(batch.cases)]
    data.encode_variants(recs, tok, ["chat"] * len(recs))
    for rec, c in zip(recs, batch.cases, strict=True):
        rec.ids, rec.answers = rec.cache["chat"]
        if c.split != "train" or len(rec.answers) != len(c.turns):
            raise ValueError("held-out family or lost answer")
        if tok.decode(list(rec.ids), skip_special_tokens=False) != data.chat_layout_text(c.messages)[0]:
            raise ValueError("chat tokenizer changed the user or assistant turns")
        for (start, end, _), (_, answer) in zip(rec.answers, c.turns, strict=True):
            if tok.decode(list(rec.ids[start:end]), skip_special_tokens=False) != answer + common.END:
                raise ValueError("chat answer not aligned")
    return recs


def fresh(tok, context, languages, recipe, seed, stats):
    """Shuffle cells, never truncate a family. Each language draws its own fresh sample."""
    rng = random.Random(f"contrast-mix:{seed}")
    streams = {}
    quotas = {}
    for i, code in enumerate(sorted(languages)):
        for j, d in enumerate((*DOMAINS, "journal")):
            if recipe.get("smoke") and j % len(languages) != i:
                continue
            n = recipe["journal" if d == "journal" else "each"]
            if n:
                cell = code+"/"+d
                streams[cell] = (journal.journals(code, seed) if d == "journal"
                                 else stream(code, d, f"{seed}:{code}"))
                quotas[cell] = n
    order = list(streams)
    for i in range(max(quotas.values(), default=0)):
        rng.shuffle(order)
        for key in order:
            if i >= quotas[key]:
                continue
            for _ in range(64):
                batch = next(streams[key], None)
                if batch is None:
                    break
                recs = encode(batch, tok)
                if all(r.size < context for r in recs):
                    stats[key].update(families=1, chats=len(recs), singles=sum(len(r.answers)==1 for r in recs),
                                      tokens=sum(r.size for r in recs),
                                      targets=sum(b-a for r in recs for a, b, _ in r.answers))
                    yield batch, recs
                    break
                stats[key]["over_context"] += 1
            if stats[key]["families"] <= i:
                raise ValueError(f"cannot fill {key} at context {context}")


def insert(seqs, masks, free, tok, eos, seed, languages, recipe, stats, save=None):
    if tok.token_to_id(common.ROLE_TOKENS["user"]) is None:
        raise ValueError("contrast training needs a chat tokenizer")
    context = seqs.shape[1]
    capacity = min(len(free), int(len(seqs)*recipe["max_share"]))
    places = random.Random(f"contrast-rows:{seed}").sample(free, capacity)
    cells = defaultdict(Counter)
    digest = hashlib.sha256()
    tokens = 0
    ledger = {}
    # Causal attention may span a separator. Never put siblings on the same row.
    # A family takes at most one position from each open row.
    open_rows = []
    for batch, recs in fresh(tok, context, languages, recipe, seed, cells):
        used = []
        tokens += sum(r.size for r in recs)
        for rec, c in zip(recs, batch.cases, strict=True):
            pos = next((i for i, (n, _, groups) in enumerate(open_rows)
                        if n >= rec.size and c.family not in groups), None)
            if pos is None:
                if not places:
                    raise ValueError("chat.contrast row budget exceeded")
                row, n, groups = places.pop(), context-1, set()
                seqs[row].fill_(-1)
                masks[row].zero_()
                seqs[row, 0] = eos
                ledger[row] = []
            else:
                n, row, groups = open_rows.pop(pos)
            start = context-n
            seqs[row, start:start+len(rec.ids)] = torch.tensor(rec.ids, dtype=seqs.dtype)
            seqs[row, start+len(rec.ids)] = eos
            for a, b, _ in rec.answers:
                masks[row, start+a:start+b] = 1
                ledger[row].append((start+a-1, start+b-1, tuple(rec.ids[a:b])))
            if n > rec.size:
                groups.add(c.family)
                used.append((n-rec.size, row, groups))
            digest.update((c.family+"\0"+c.text+"\0").encode())
            if save:
                print(json.dumps(c.record(), ensure_ascii=False), file=save)
        # Keep a bounded packing window even for millions of turns.
        open_rows = (open_rows + used)[-256:]
        if tokens + len(ledger) > recipe["tokens"]:
            raise ValueError("chat.contrast token budget exceeded")
    stats.update(cells=dict(cells), records=sum(v["chats"] for v in cells.values()), tokens=tokens,
                 token_cap=recipe["tokens"], rows=len(ledger), row_cap=capacity, total_rows=len(seqs),
                 occupied_tokens=tokens+len(ledger), sha256=digest.hexdigest(), targets=0)
    return ledger


def count(ledger, offset, targets, stats):
    """Verify every shifted answer token and the absence of other loss on reserved rows."""
    for i, target in enumerate(targets):
        if (spans := ledger.pop(offset+i, None)) is None:
            continue
        row = target.tolist()
        expected = [-100] * len(row)
        for a, b, values in spans:
            expected[a:b] = values
            stats["targets"] += b-a
        if row != expected:
            raise ValueError("incorrect contrast supervision")


def main():
    """CPU capacity check with the real tokenizer and the largest available replay window."""
    import argparse
    from pathlib import Path
    import tomllib

    from training import tokenizer

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", type=Path, default=Path("training/configs/qwen3-l-families.toml"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chats", type=Path, help="write the exact contrast records in packing order")
    args = parser.parse_args()
    cfg = tomllib.loads(args.config.read_text("utf-8"))
    chat = cfg["chat"]
    languages = cfg["data"]["languages"]
    recipe = options(chat, languages)
    version = common.stats()["version"]
    name = tokenizer.for_config(cfg, version)
    tok = tokenizer.load(name)
    batch = cfg["train"]["batch"]
    total = chat["dialogue"]["steps"]*batch
    rows = torch.full((total, cfg["model"]["context"]), -1, dtype=torch.int32)
    masks = torch.zeros_like(rows)
    stats = dict(seed=args.seed, tokenizer=name, version=version)
    with (args.chats.open("x", encoding="utf-8", newline="\n") if args.chats else nullcontext()) as out:
        ledger = insert(rows, masks, list(range(total)), tok, data.eos_id(tok), args.seed+7919,
                        languages, recipe, stats, out)
    for i in range(0, total, batch):
        labels = rows[i:i+batch].masked_fill(masks[i:i+batch] == 0, -100)
        count(ledger, i, labels[:, 1:], stats)
    if ledger or int((rows >= 0).sum()) != stats["occupied_tokens"] or int(masks.sum()) != stats["targets"]:
        raise ValueError("incorrect chat accounting")
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(stats, file, indent=2)
    print({k: v for k, v in stats.items() if k != "cells"})


if __name__ == "__main__":
    main()
