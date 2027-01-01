"""Fit complete families into standard training or a fixed chat replay experiment."""
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import nullcontext
import hashlib
import json
import random
import warnings

import torch

from nsm.core.contrast import DOMAINS as BASE_DOMAINS, binding, journal, panels, stream
from nsm.core.contrast.surface import CODES
from nsm.core.contrast import equivalent
from training import access, access_pool, common, data


# The fixed replay comparison and older checkpoints use this exact shuffle population.
LEGACY_DOMAINS = ("transfer", "visit", "space", "circuit", "belief", "domino", "logic")
DOMAINS = (*BASE_DOMAINS, *panels.TRAIN, *binding.TASKS)


def padding_domains(state):
    """Even a checkpoint saved within the first window must redraw the original stream."""
    return DOMAINS if state is None else tuple(state.get("contrast_domains") or LEGACY_DOMAINS)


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


def dependency_forms(state=None):
    """Redraw the exact event forms even on a first-epoch resume."""
    from nsm.core.contrast import dependency
    return dependency.FORMS if state is None else tuple(state.get("dependency_forms") or ("base",))


def wording_version(state=None):
    if state is None:
        return equivalent.VERSION
    version = state.get("contrast_wording")
    return 1 if version is None else version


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
    d["domains"] = LEGACY_DOMAINS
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


def quotas_for(languages, recipe):
    for i, code in enumerate(sorted(languages)):
        for j, d in enumerate((*recipe["domains"], "journal")):
            if recipe.get("smoke") and j % len(languages) != i:
                continue
            n = recipe["journal" if d == "journal" else "each"]
            if d in panels.TRAIN:
                # One complete four-chat family exercises the smoke path.
                n = int(d == "panel-one") if recipe.get("smoke") else panels.quota(d)
            if d in binding.TASKS:
                n = int(d == "bind-position") if recipe.get("smoke") else binding.quota(d)
            if n:
                yield code, d, n


def interleave(ordinary, extra, rng):
    rng.shuffle(extra)
    if not ordinary:
        yield from extra
    for i, key in enumerate(ordinary):
        yield key
        yield from extra[i*len(extra)//len(ordinary):(i+1)*len(extra)//len(ordinary)]


def draw_order(quotas, rng):
    """Keep earlier cells in their original order, including the panel shuffle."""
    base, extra, roles = [], [], []
    for cell, n in quotas.items():
        domain = cell.split("/")[1]
        if domain in binding.TASKS:
            roles.extend([cell]*n)
        elif domain in panels.TRAIN:
            extra.extend([cell]*n)
        else:
            base.append(cell)
    ordinary = []
    for i in range(max((quotas[key] for key in base), default=0)):
        rng.shuffle(base)
        ordinary.extend(key for key in base if i < quotas[key])
    previous = list(interleave(ordinary, extra, rng))
    yield from interleave(previous, roles, rng)


def fresh(tok, context, languages, recipe, seed, stats):
    """Shuffle cells, never truncate a family. Each language draws its own fresh sample."""
    rng = random.Random(f"contrast-mix:{seed}")
    streams = {}
    quotas = {}
    for code, d, n in quotas_for(languages, recipe):
        cell = code+"/"+d
        if d in panels.TRAIN or d in binding.TASKS:
            source = panels if d in panels.TRAIN else binding
            streams[cell] = source.batches(code, d, f"{seed}:{code}")
            quotas[cell] = n
            continue
        streams[cell] = (journal.journals(code, seed) if d == "journal"
                         else stream(code, d, f"{seed}:{code}",
                                     wording=recipe.get("wording", 1),
                                     forms=recipe.get("dependency_forms") if d == "dependency" else None))
        quotas[cell] = n
    for key in draw_order(quotas, rng):
        for _ in range(64):
            batch = next(streams[key], None)
            if batch is None:
                raise ValueError(f"cannot fill {key} at context {context}")
            recs = encode(batch, tok)
            if all(r.size < context for r in recs):
                stats[key].update(families=1, chats=len(recs), singles=sum(len(r.answers)==1 for r in recs),
                                  tokens=sum(r.size for r in recs),
                                  targets=sum(b-a for r in recs for a, b, _ in r.answers))
                yield batch, recs
                break
            stats[key]["over_context"] += 1
        else:
            raise ValueError(f"cannot fill {key} at context {context}")


class Holes:
    """One chat per eligible row. Reserve an entire batch before writing any token."""

    def __init__(self, seqs, eligible, eos, seed):
        self.width = seqs.shape[1]
        self.bins = defaultdict(list)
        used = (seqs >= 0).sum(dim=1, dtype=torch.int32)
        rows = (eligible & (used > 0) & (used < self.width)).nonzero().flatten()
        if not (seqs[rows, used[rows]-1] == eos).all():
            raise ValueError("missing separator before contrast chat")
        for row, start in zip(rows.tolist(), used[rows].tolist(), strict=True):
            self.bins[self.width-start].append(row)
        self.rooms = sorted(self.bins)
        rng = random.Random(seed)
        for rows in self.bins.values():
            rng.shuffle(rows)

    def reserve(self, recs):
        slots = {}
        for i in sorted(range(len(recs)), key=lambda i: -recs[i].size):
            size = recs[i].size
            # Round up where possible so a tight fit does not reveal the exact answer length.
            pos = bisect_left(self.rooms, (size+15)//16*16)
            if pos == len(self.rooms):
                pos = bisect_left(self.rooms, size)
            if pos == len(self.rooms):
                for room, row in reversed(slots.values()):
                    if not self.bins[room]:
                        self.rooms.insert(bisect_left(self.rooms, room), room)
                    self.bins[room].append(row)
                return None
            room = self.rooms[pos]
            slots[i] = room, self.bins[room].pop()
            if not self.bins[room]:
                self.rooms.pop(pos)
        return [(slots[i][1], self.width-slots[i][0]) for i in range(len(recs))]


JOURNALS = 120                      # the most journal chats a periodic run asks of a language


class Padding:
    """Spread a single seeded draw over main epochs and the optional chat tail.

    The checkpoint needs only completed window reports. Replaying the draw
    restores pending batches and regenerates an interrupted window exactly.
    """

    def __init__(self, tok, context, languages, seed, steps, *, smoke=False, completed=(), domains=DOMAINS,
                 scale=1.0, forms=None, wording=equivalent.VERSION):
        if not languages or set(languages)-set(CODES) or len(set(languages)) != len(languages):
            raise ValueError("contrast needs distinct supported languages")
        if tok.token_to_id(common.ROLE_TOKENS["user"]) is None:
            raise ValueError("contrast training needs a chat tokenizer")
        if scale < 1:
            raise ValueError("contrast scale below one: a run's chats are never fewer than a ten-epoch run's")
        self.recipe = dict(each=64, journal=32, tokens=14_000_000, domains=domains)
        if scale != 1:
            # a periodic run: a ten-epoch run's chats for every ten epochs of the release. The
            # journals are a bounded set (127-128 usable a language at 0.35.0), so they stop there
            self.recipe.update({k: round(self.recipe[k] * scale) for k in ("each", "journal", "tokens")})
            self.recipe["journal"] = min(self.recipe["journal"], JOURNALS)
            self.recipe["scale"] = scale
        self.recipe["dependency_forms"] = dependency_forms() if forms is None else forms
        self.recipe["wording"] = wording
        if smoke:
            self.recipe.update(each=1, journal=0, smoke=True)
        self.quotas = {code+"/"+task: n for code, task, n in quotas_for(languages, self.recipe)}
        self.total = sum(self.quotas.values())
        self._warned = False
        # A short chat tail and a partial last epoch have less padding.
        # Use cumulative integer quotas so rounding never discards a batch.
        total_steps = sum(steps)
        if not total_steps or any(n <= 0 for n in steps):
            raise ValueError("contrast needs a positive length for each window")
        self.stops = []
        elapsed = 0
        for n in steps:
            elapsed += n
            self.stops.append(elapsed*self.total//total_steps)
        self.seed = seed
        self.history = list(completed)
        self.draws = fresh(tok, context, languages, self.recipe, seed, defaultdict(Counter))
        self.pending = {}
        self.drawn = 0
        if self.history:
            last = self.history[-1]
            if len(self.history) > len(steps) or last["drawn"] > self.stops[len(self.history)-1]:
                raise ValueError("contrast plan changed since the checkpoint")
            pending = set(last["pending"])
            for i in range(last["drawn"]):
                item = next(self.draws)
                if i in pending:
                    self.pending[i] = item
            self.drawn = last["drawn"]

    def fill(self, seqs, masks, eligible, eos, phase, save=None, *, trace=None):
        index = len(self.history)
        if index >= len(self.stops):
            raise ValueError("unexpected contrast window")
        holes = Holes(seqs, eligible, eos, f"contrast-padding:{self.seed}:{index}")
        cells = defaultdict(Counter)
        used = sum(w["tokens"] for w in self.history)
        budget = self.recipe["tokens"] - used
        digest = hashlib.sha256()
        stop = self.stops[index]
        over_budget = 0
        # A family that did not fit has first claim on the next window.
        for i in [*self.pending, *range(self.drawn, stop)]:
            if not holes.rooms:
                break
            if i == self.drawn:
                self.pending[i] = next(self.draws)
                self.drawn += 1
            batch, recs = self.pending[i]
            cost = sum(r.size for r in recs)
            if cost > budget:
                over_budget += 1
                continue
            slots = holes.reserve(recs)
            if slots is None:
                continue
            del self.pending[i]
            budget -= cost
            first = batch.cases[0]
            cell = cells[first.code+"/"+first.domain]
            cell.update(families=1, tokens=cost, chats=len(recs))
            if first.domain == "dependency":
                cell["form_"+batch.surface.form] += 1
            if batch.surface and batch.surface.reading:
                cell["reading_"+batch.surface.reading] += 1
            for (row, start), r, c in zip(slots, recs, batch.cases, strict=True):
                if trace is not None:
                    trace.live(row, "contrast", r)
                end = start+r.size
                seqs[row, start:end-1] = torch.as_tensor(r.ids, dtype=seqs.dtype)
                seqs[row, end-1] = eos
                masks[row, start:end] = 0
                for a, b, _ in r.answers:
                    masks[row, start+a:start+b] = 1
                    cell["targets"] += b-a
                cell["singles"] += len(r.answers) == 1
                digest.update(f"{row}:{start}:{c.family}\0{c.text}\0".encode())
                if save:
                    print(json.dumps(c.record(), ensure_ascii=False), file=save)
        totals = sum(cells.values(), Counter())
        report = dict(phase=phase, drawn=self.drawn, pending=list(self.pending), over_budget=over_budget,
                      cells=dict(cells), sha256=digest.hexdigest(), tokens=totals["tokens"],
                      records=totals["chats"], targets=totals["targets"])
        self.history.append(report)
        print(f"contrast in {phase}: {report['records']:,} chats, {report['targets']:,} targets, "
              f"{len(self.pending)} batches pending ({over_budget} over token cap)", flush=True)
        return report["tokens"]

    def report(self):
        cells = defaultdict(Counter)
        for window in self.history:
            for key, counts in window["cells"].items():
                cells[key].update(counts)
        totals = sum(cells.values(), Counter())
        shortfalls = {}
        if len(self.history) == len(self.stops):
            # The last window may run out of rows before drawing every
            # family. Pending ids alone would miss those undrawn cells.
            for key, planned in self.quotas.items():
                delivered = cells.get(key, {}).get("families", 0)
                if delivered < planned:
                    shortfalls[key] = planned - delivered
            if shortfalls and not self._warned:
                details = ", ".join(f"{key}={n}" for key, n in shortfalls.items())
                warnings.warn(f"Contrast delivered {totals['families']}/{self.total} families. "
                              f"Missing by language/task: {details}. "
                              f"Over token cap in final window: {self.history[-1].get('over_budget', 0)}. "
                              f"Undrawn: {self.total-self.drawn}.", RuntimeWarning, stacklevel=2)
                self._warned = True
        return dict(mode="padding", seed=self.seed, recipe=self.recipe, windows=self.history,
                    cells=dict(cells), records=totals["chats"], targets=totals["targets"],
                    occupied_tokens=totals["tokens"], token_cap=self.recipe["tokens"],
                    planned_batches=self.total, delivered_batches=totals["families"], shortfalls=shortfalls)


def insert(seqs, masks, free, tok, eos, seed, languages, recipe, stats, save=None, *, trace=None):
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
            if trace is not None:
                trace.live(row, "contrast", rec)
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
    parser.add_argument("--config", type=Path, default=Path("training/configs/experiments/contrast/l-families.toml"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chats", type=Path, help="write the exact contrast records in packing order")
    args = parser.parse_args()
    cfg = tomllib.loads(common.config_path(args.config).read_text("utf-8"))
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
