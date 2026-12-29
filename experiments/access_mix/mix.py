"""Compare access schedules on the two audited seed-zero exports. No model needed."""

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import random

from nsm.core.geography import AXES
from nsm.core.realize import Language

ROOT = Path("training/checkpoints/access-study")
EPOCHS = 10


@dataclass(frozen=True)
class Item:
    prompt: str
    answer: str
    op: str
    domain: str
    facts: tuple

    @property
    def key(self):
        return self.prompt, self.answer


def load(folder):
    with gzip.open(folder / "records.jsonl.gz", "rt", encoding="utf-8") as file:
        for r in map(json.loads, file):
            user, reply = r["messages"]
            yield r["split"], Item(user["content"], reply["content"], r["op"], r["domain"], tuple(r["facts"]))


def inputs(code):
    whole = ROOT / "full" / code
    split = defaultdict(list)
    for part, r in load(whole):
        split[part].append(r)
    fixed = [r for part, r in load(ROOT / "fixed" / code) if part == "train"]
    train = {r.key: r for r in split["train"]}
    assert len(train) == len(split["train"]) and all(r.key in train for r in fixed)
    assert not {p for p, _ in train} & {r.prompt for r in split["valid"]}
    return fixed, split


def eligible(code, full):
    """Expand ordinary facts. Keep the release's narrow treatment of high-volume drills."""
    lang = Language.load(code)
    formal = set(lang.access.get("formal_parts", ()))
    labels = {}
    # Recover copy-only clozes using exactly the generator's span rule.
    from nsm.core.access import inventory
    from nsm.core.access.questions import queries

    db = inventory(lang)
    for q in queries(db, 0):
        if q.op == "context":
            f = q.facts[0]
            start, n = q.args
            labels[q.prompt] = db.labels[f.value][start : start + n].lower() == db.labels[f.subject].lower()
    for r in full:
        src, rel, _, _ = r.facts[0].split("/", 3)
        if src in ("pos", "names") or rel in AXES:
            continue
        if r.op == "context" and labels[r.prompt]:
            continue
        if any(f.split("/")[1] == "count" and f.split("/")[2] in formal for f in r.facts):
            continue
        yield r


def rotation(fixed, candidates, seed, one_answer=True, epochs=EPOCHS):
    """Spend exactly the baseline's slots. Keep every baseline text in the cycle.

    Distribute answers to the same prompt over different epochs. Fill spare
    slots with the least replayed baseline questions, skipping used prompts.
    In the exhaustive control only, allow more answers than epochs.
    """
    rng = random.Random(seed)
    groups = defaultdict(list)
    base = {r.key for r in fixed}
    for r in fixed:
        groups[r.prompt].append(r)
    for r in candidates:
        if r.key not in base:
            groups[r.prompt].append(r)
    if len({r.prompt for r in fixed}) != len(fixed):
        raise ValueError("fixed prompts must be distinct")
    plan = [[] for _ in range(epochs)]
    groups = list(groups.values())
    rng.shuffle(groups)
    index = 0
    for group in groups:
        rng.shuffle(group)
        group.sort(key=lambda r: r.key not in base)
        for r in group[: epochs if one_answer else None]:
            plan[index].append(r)
            index = (index + 1) % epochs
    counts = Counter()
    for rows in plan:
        if len(rows) > len(fixed):
            raise ValueError("budget too small to rotate this inventory")
        used = {r.prompt for r in rows}
        fill = [r for r in fixed if r.prompt not in used]
        rng.shuffle(fill)
        fill.sort(key=lambda r: counts[r.prompt])
        extra = fill[: len(fixed) - len(rows)]
        counts.update(r.prompt for r in extra)
        rows.extend(extra)
        assert len(rows) == len(fixed)
        if one_answer:
            assert len({r.prompt for r in rows}) == len(rows)
    return plan


def schedules(code, fixed, full, seed=0):
    return {
        "fixed": [fixed] * EPOCHS,
        "full": rotation(fixed, full, seed, False),
        "balanced": rotation(fixed, eligible(code, full), seed),
    }


def token_budget(fixed, plan, excluded, sizes):
    """Drop held-out questions, then take replay out before cutting unique text.

    Rotation writes each unique text to the epoch prefixes before appending
    replay. Preserve those prefixes and spend the remaining budget on replay.
    """
    budget = sum(sizes[r.key] for r in fixed)
    unique = {r.key for epoch in plan for r in epoch}
    q, remainder = divmod(len(unique), len(plan))
    kept = set()
    for i, epoch in enumerate(plan):
        n = q + int(i < remainder)
        keep = [r for r in epoch[:n] if r.prompt not in excluded]
        replay = [r for r in epoch[n:] if r.prompt not in excluded]
        kept.update(r.key for r in keep)
        free = budget - sum(sizes[r.key] for r in keep)
        if free < 0:
            raise ValueError("the mandatory examples exceed the fixed token budget")
        for r in replay:
            if sizes[r.key] <= free:
                keep.append(r)
                free -= sizes[r.key]
        yield keep
    assert kept == {k for k in unique if k[0] not in excluded}


def analyze(code, tok):
    fixed, split = inputs(code)
    whole = ROOT / "full" / code
    pairs = defaultdict(set)
    # A deduplicated row in records.jsonl.gz contains just the first proof.
    # Replay every proof so the counts match the exhaustive audit.
    from nsm.core.access import generate, inventory
    from nsm.core.access.plan import applicable

    db = inventory(Language.load(code))
    for rec, text in generate(db):
        q = rec.query
        key = q.prompt, text.split("\n< ", 1)[1]
        pairs[key].update((f.key, q.op) for f in q.facts if q.op in applicable(f, db))
    all_pairs = set().union(*(pairs[r.key] for r in split["train"]))
    stats = json.loads((whole / "summary.json").read_text(encoding="utf-8"))
    assert len(all_pairs) == stats["coverage"]["train"]
    rare = {
        row["id"]
        for row in csv.DictReader((whole / "concepts.csv").open(encoding="utf-8-sig"))
        if int(row["incoming"]) <= 1
    }
    from training.data import chat_layout_text

    msgs = [
        [dict(role="user", content=r.prompt), dict(role="assistant", content=r.answer)]
        for r in split["train"]
    ]
    enc = tok.encode_batch([chat_layout_text(m)[0] for m in msgs], add_special_tokens=False)
    sizes = {r.key: len(t.ids) + 1 for r, t in zip(split["train"], enc)}
    assert max(sizes.values()) < 512
    report = {}
    plans = schedules(code, fixed, split["train"])
    held = {r.prompt for part in ("valid", "probe") for r in split[part]}
    plans["guarded"] = list(token_budget(fixed, plans["balanced"], held, sizes))
    for name, plan in plans.items():
        seen = set()
        exposures = Counter()
        collisions = 0
        trajectory = []
        covered = set()
        for epoch in plan:
            collisions += len(epoch) - len({r.prompt for r in epoch})
            for r in epoch:
                seen.add(r.key)
                covered.update(pairs[r.key])
                exposures["chat_tokens"] += sizes[r.key]
                exposures["rows"] += 1
                exposures["geography"] += r.domain == "geography"
                exposures["direction"] += r.facts[0].split("/")[1] in AXES
                exposures["pos_names"] += r.facts[0].split("/")[0] in ("pos", "names")
            trajectory.append(len(covered))
        assert not covered - all_pairs
        both = [
            set(f.split("/")[2] for f, op in covered if op == action) for action in ("define", "recognize")
        ]
        report[name] = dict(
            exposures,
            unique=len(seen),
            same_epoch_repeats=collisions,
            held_prompts=len({p for p, _ in seen} & held),
            pairs=len(covered),
            rare_both=len(rare.intersection(*both)),
            by_epoch=trajectory,
            by_operation=Counter(op for _, op in covered),
        )
    assert report["guarded"]["held_prompts"] == 0
    assert report["guarded"]["chat_tokens"] <= report["fixed"]["chat_tokens"]
    assert report["full"]["rare_both"] == stats["sample"]["rare_both"]
    assert report["full"]["pairs"] == len(all_pairs)
    return report


if __name__ == "__main__":
    from training.tokenizer import load as tokenizer

    tok = tokenizer("bpe8k-de-en-es-fr-pl-uk-d0.26.1-chat-digits")
    result = {}
    for code in Language.available():
        result[code] = analyze(code, tok)
        print(code, {k: (v["pairs"], v["rare_both"]) for k, v in result[code].items()}, flush=True)
        (ROOT / "mix.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
