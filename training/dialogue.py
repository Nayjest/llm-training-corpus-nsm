"""Quota-controlled whole chat rows. The auditor and the optimiser consume the same tensors."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import itertools
import json
import random
import re

import torch

from nsm.core.dialogue import CODES, OPS, stream
from training import common, data


def options(chat, languages, smoke=False):
    if "dialogue" not in chat:
        return None
    d = dict(chat["dialogue"])
    if not chat.get("enabled") or not languages or set(languages) - set(CODES) or len(set(languages)) != len(languages):
        raise ValueError("dialogue needs chat.enabled and distinct supported languages")
    if set(d) - {"each", "steps", "max_share", "quotas"}:
        raise ValueError(f"unknown dialogue option: {d}")
    quotas = d.get("quotas", {})
    if set(quotas) - set(OPS) or any(type(n) is not int or n < 0 for n in quotas.values()):
        raise ValueError(f"invalid dialogue quotas: {quotas}")
    if (any(type(d.get(k)) is not int for k in ("each", "steps")) or d["each"] < 0 or d["steps"] < 1
            or type(d.get("max_share")) not in (int, float) or not 0 < d["max_share"] <= 1):
        raise ValueError(f"invalid dialogue budget: {d}")
    if smoke:
        d.update(each=min(d["each"], 2), quotas={}, steps=8)
    return d


@dataclass
class Cell:
    rejected: Counter = field(default_factory=Counter)
    scenes: set = field(default_factory=set)
    frames: set = field(default_factory=set)
    moves: set = field(default_factory=set)
    replies: set = field(default_factory=set)
    depth: Counter = field(default_factory=Counter)
    languages: Counter = field(default_factory=Counter)
    prompts: set = field(default_factory=set)
    targets: int = 0
    focal: int = 0
    used: int = 0
    short: int = 0

    def add(self, case):
        self.scenes.add(case.scene)
        self.frames.add(case.frames)
        self.moves.add(case.frames[case.focus+2])
        self.depth[len(case.turns)] += 1
        self.languages[case.dest or case.code] += 1
        prompt, reply = case.turns[case.focus]
        self.short += len(re.findall(r"\w+(?:['’-]\w+)*", prompt)) <= 3
        self.replies.add(reply)
        prefix = case.turns[:case.focus] + ((prompt,),)
        self.prompts.add(hashlib.sha256(repr(prefix).encode()).digest())

    def report(self):
        if self.used != len(self.prompts):
            raise ValueError(f"focal prompt collision or lost dialogue: {len(self.prompts)} vs {self.used}")
        return dict(records=self.used, targets=self.targets, focal_targets=self.focal, scenes=len(self.scenes),
                    frames=len(self.frames), moves=len(self.moves), replies=len(self.replies), short=self.short,
                    turns=dict(self.depth), languages=dict(self.languages), rejected=dict(self.rejected))


def fresh(tok, context, seed, languages, recipe, cells, save):
    """Retry in the same cell after applying the real chat template and context bound."""
    if tok.token_to_id(common.ROLE_TOKENS["user"]) is None:
        raise ValueError("dialogue training requires a chat tokenizer")
    quotas = {(code, op): recipe.get("quotas", {}).get(op, recipe["each"])
              for code in sorted(languages) for op in OPS}
    streams = {k: stream(*k, seed, stats=cells[k].rejected) for k, n in quotas.items() if n}
    if not streams:
        raise ValueError("no dialogue operations selected")
    order = list(streams)
    rng = random.Random(f"dialogue-mix:{seed}")
    for i in range(max(quotas.values())):
        rng.shuffle(order)
        for key in order:
            if i >= quotas[key]:
                continue
            cell = cells[key]
            for _ in range(128):
                case = next(streams[key])
                rec = data.Record(case.code, "train", i, case.text, [], [])
                ids, spans = data.variant(rec, tok, "chat")
                if len(ids) + 2 > context:
                    cell.rejected["length"] += 1
                    continue
                if len(spans) != len(case.turns) or any(ids[b-1] != tok.token_to_id(common.END) for _, b, _ in spans):
                    raise ValueError(f"lost an answer in {case}")
                cell.add(case)
                if save is not None:
                    print(json.dumps(case.record(), ensure_ascii=False), file=save)
                rec.ids, rec.answers = rec.cache["chat"]
                yield rec, case.focus, key
                break
            else:
                raise ValueError(f"cannot fill {key} at context {context}")


def chunks(items, length=2048):
    source = iter(items)
    while part := list(itertools.islice(source, length)):
        yield part


def insert(seqs, masks, free, tok, eos, seed, languages, recipe, save=None, *, trace=None):
    """A ledger ties the shuffled records to shifted loss positions in actual batches."""
    cells = defaultdict(Cell)
    ledger = {}
    if not recipe["each"] and not any(recipe.get("quotas", {}).values()):
        return cells, ledger  # matched replay, same row budget and instruction sampler
    capacity = min(len(free), int(len(seqs) * recipe["max_share"]))
    places = random.Random(f"dialogue-rows:{seed}").sample(free, capacity)
    context = seqs.shape[1]
    draws = fresh(tok, context, seed, languages, recipe, cells, save)
    at = 0
    for j, part in enumerate(chunks(draws)):
        recs = [rec for rec, _, _ in part]
        rows, _, mask = data.packed(recs, context, eos, seed, j, answer_only=True)
        if at + len(rows) > capacity:
            raise ValueError(f"chat.dialogue would exceed {capacity} rows. Increase steps or max_share, or lower quotas")
        selected = places[at:at+len(rows)]
        seqs[selected], masks[selected] = rows, mask
        at += len(rows)
        # Reconstruct the position of each whole record in the packer's shuffled order.
        order = list(range(len(part)))
        random.Random(f"{seed}:{j}").shuffle(order)
        row, start = 0, 1
        for index in order:
            rec, focus, key = part[index]
            if start + rec.size > context:
                start, row = 1, row + 1
            if rows[row, start:start+rec.size-1].tolist() != list(rec.ids) or rows[row, start+rec.size-1] != eos:
                raise ValueError("dialogue packing order changed")
            spans = tuple((start+a-1, start+b-1) for a, b, _ in rec.answers)
            if trace is not None:
                trace.live(selected[row], "dialogue", rec)
            ledger.setdefault(selected[row], []).append((cells[key], spans, focus))
            start += rec.size
    return cells, ledger


def count_batch(ledger, offset, targets):
    """Inspect labels AFTER masking and causal shifting, including the last partial batch."""
    keep = targets.ne(-100).cpu().numpy()
    for i, mask in enumerate(keep):
        if offset+i not in ledger:
            continue
        total = 0
        for cell, spans, focus in ledger.pop(offset+i):
            sizes = [int(mask[a:b].sum()) for a, b in spans]
            if sizes != [b-a for a, b in spans]:
                raise ValueError("missing dialogue supervision")
            total += sum(sizes)
            cell.targets += sum(sizes)
            cell.focal += sizes[focus]
            cell.used += 1
        if total != mask.sum():
            raise ValueError("unexpected supervision outside dialogue answers")


def report(cells, ledger, stats):
    if ledger:
        raise ValueError("some scheduled dialogue rows never reached the loss")
    stats["cells"] = {f"{c}/{op}": cell.report() for (c, op), cell in sorted(cells.items())}
    stats["targets"] = sum(cell.targets for cell in cells.values())
    stats["records"] = sum(cell.used for cell in cells.values())
    stats["focal_targets"] = sum(cell.focal for cell in cells.values())


def replay(recs, tok, eos, context, seed, wanted, *, trace=None):
    """Bound intermediate packing memory for the long chat phase."""
    seqs = torch.empty((wanted, context), dtype=torch.int32)
    masks = torch.empty_like(seqs)
    at = 0
    for j, part in enumerate(chunks(random.Random(f"chat-sample:{seed}").sample(recs, len(recs)), 4096)):
        block = type(trace)() if trace is not None else None
        rows, _, mask = data.packed(part, context, eos, seed, j, tok, {"chat": 1.0}, answer_only=True,
                                    trace=block)
        n = min(len(rows), wanted-at)
        if trace is not None:
            trace.extend(block, at)
        seqs[at:at+n], masks[at:at+n] = rows[:n], mask[:n]
        at += n
        if at == wanted:
            return seqs, float((seqs >= 0).float().mean()), masks
    raise ValueError(f"only {at} replay rows for {wanted} scheduled chat rows")
