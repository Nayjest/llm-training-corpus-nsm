"""Coverage from inventory to a real release split and bounded train draw."""

from collections import Counter, defaultdict
from dataclasses import asdict
import csv
import gzip
import json

from nsm import chat, release
from nsm.concepts import level_of
from nsm.core import meaning, plan, yamlio
from nsm.core.corpus import Item
from nsm.core.story import Library
from nsm.lexicon.model import Lexicon
from . import generate
from .inventory import census, inventory
from .plan import applicable, stable
from .readback import Reader

STAGES = ("available", "generated", "unique", "train", "valid", "probe", "sample")
DIMENSIONS = ("domain", "operation", "source")


def catalog(db):
    """Report dynamic sources as such. Their predicates require a scene."""
    library = Library.load()
    db.catalog.update(packs=library.packs, scenarios=sorted(library.scenarios),
                      actions=sorted(library.actions), states=sorted(plan.laws().body),
                      feelings=sorted(plan.laws().polarity.items()), classes=library.objects,
                      book_groups=db.passages)
    if db.lang.access.get("dictionary"):
        lexicon = Lexicon.load()
        db.catalog["dictionary"] = [(w.lemma, w.kind.value, w.prime, w.definition)
                                    for w in lexicon.words.values()]
        db.catalog["dictionary_forms"] = sorted(lexicon.by_form)
    return db.catalog


def concepts(db, folder, stages):
    """Keep the gaps in prose visible, even without an edge to generate."""
    cards = meaning.concepts().cards
    fields = ("define", "recognize", "context", "example", "class", "property", "part", "whole",
              "function", "quantity", "multiply", "opposite", "apply", "infer", "verify", "list")
    evidence = defaultdict(set)
    for f in db.facts:
        for op in applicable(f, db):
            key = f.subject.rsplit(":", 1)[-1] if f.relation == "scene" else f.subject
            if op in ("opposite_back", "part"):
                key = f.value
                op_name = "opposite" if op == "opposite_back" else op
            else:
                op_name = op
            evidence[key, op_name].add((f.key, op))
    incoming = Counter(k for c in cards.values() for k in set(c.needs))
    counts = defaultdict(Counter)
    with (folder / "concepts.csv").open("w", encoding="utf-8-sig", newline="") as file:
        out = csv.writer(file)
        out.writerow(["id", "area", "word", "incoming", *fields])
        for key, card in cards.items():
            row = []
            for field in fields:
                pairs = evidence[key, field]
                status = next((stage for stage in ("sample", "train", "valid", "probe")
                               if pairs & stages[stage]), None)
                if not status:
                    if not pairs:
                        status = "no typed evidence"
                    elif all(k in db.blocked for k, _ in pairs):
                        status = "blocked"
                    else:
                        status = "uncovered"
                counts[field][status] += 1
                row.append(status)
            out.writerow([key, card.area, db.labels.get(key, ""), incoming[key], *row])
    return counts


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def split(db, seed, folder, stages, full):
    reader = Reader(db, seed)
    held = release.Held.of(db.lang)
    stats = Counter()
    seen = {}
    routes = {}
    train = []
    texts = defaultdict(list)
    rows = []
    truth = defaultdict(Counter)
    labels = db.lang.access["special"]["truth"]
    old = {part: set((release.OUT / db.lang.code / f"{part}.txt").read_text(
        encoding="utf-8").strip().split("\n\n")) for part in release.PARTS}
    with gzip.open(folder / "records.jsonl.gz", "wt", encoding="utf-8") as file:
        for record, text in generate(db, seed, full=full, available=stages["available"]):
            q = record.query
            if not reader.accepts(text):
                raise ValueError(f"unverified {q.key}: {text}")
            messages = chat.messages_of(text)
            if not messages or chat.corpus_of(messages) != text:
                raise ValueError(f"chat round trip: {text}")
            pairs = {(f.key, q.op) for f in q.facts if q.op in applicable(f, db)}
            if not pairs:
                raise ValueError(f"unaccounted operation: {q.key}")
            stages["generated"].update(pairs)
            stats["generated"] += 1
            item = Item(type="access", tags=record.tags, text=text)
            part = release.split_of(item, held)
            if part != "probe" and routes.setdefault(q.prompt, part) != part:
                raise ValueError(f"prompt in training and validation: {q.prompt}")
            if text in seen:
                previous, proofs = seen[text]
                if part != previous:
                    raise ValueError(f"conflicting splits for {text}")
                proofs.update(pairs)
                stages[part].update(pairs)
                stages["unique"].update(pairs)
                continue
            seen[text] = part, pairs
            stages["unique"].update(pairs)
            stages[part].update(pairs)
            stats[part] += 1
            if text in old[part]:
                stats["also_in_" + part] += 1
            if part == "train":
                if held.shows(item) or text in old["valid"] or text in old["probe"]:
                    raise ValueError(f"cross-split overlap: {text}")
                train.append((q, text, pairs))
            if q.op in ("verify", "unknown"):
                truth[part][labels.index(messages[-1]["content"])] += 1
            texts[part].append(text)
            data = dict(type="access", split=part, layer=level_of(record.ids), op=q.op,
                        domain=q.domain, facts=[f.key for f in q.facts], messages=messages)
            rows.append(dict(type="access", split=part, layer=data["layer"], text=text))
            file.write(json.dumps(data, ensure_ascii=False) + "\n")
    stats["unique"] = len(seen)
    (folder / "records.yaml").write_text(yamlio.dumps(rows, block_keys=frozenset({"text"})), encoding="utf-8")
    for part in release.PARTS:
        (folder / f"{part}.txt").write_text("\n\n".join(texts[part]) + "\n", encoding="utf-8")
    return train, stats, truth


def sample(train, budget, db, seed, stages, folder, truth):
    """Keep rare members and new obligations before repeats, rotate strata."""
    freq = Counter(f.key for q, _, _ in train for f in q.facts)
    labels = db.lang.access["special"]["truth"]
    rare = set(db.catalog["rare_names"])
    targets = {"names:" + name for name in rare}
    incoming = Counter(k for card in meaning.concepts().cards.values() for k in set(card.needs))
    tail = {k for k in db.catalog["cards"] if incoming[k] <= 1}
    local = {f.subject for f in db.facts if f.relation == "meaning" and f.key not in db.blocked}
    eligible = {r.facts[0].subject for r, _, _ in train if r.op == "define"}
    buckets = defaultdict(list)
    for i, (q, _, _) in enumerate(train):
        priority = (not any(f.subject in targets or f.subject in tail for f in q.facts),
                    min(freq[f.key] for f in q.facts), stable(i, seed))
        buckets[q.op, q.domain].append((priority, i))
    for group in buckets.values():
        group.sort(reverse=True)
    order = []
    while buckets:
        for key in list(buckets):
            order.append(buckets[key].pop()[1])
            if not buckets[key]:
                del buckets[key]
    initial, multiple, single, reserve = [], [], [], []
    represented, used = set(), set()
    for i in order:
        q, _, pairs = train[i]
        key = q.op, q.domain
        gain = len(pairs - used)
        if key not in represented:
            initial.append(i)
            represented.add(key)
        elif gain > 1 or (gain and q.op in ("list", "filtered_list")):
            multiple.append(i)
        elif gain == 1:
            single.append(i)
        else:
            reserve.append(i)
        used.update(pairs)
    count = 0
    exposed = set()
    definitions = defaultdict(set)
    with (folder / "sample.txt").open("w", encoding="utf-8") as out:
        for i in (initial + multiple + single + reserve)[:budget or None]:
            q, text, pairs = train[i]
            stages["sample"].update(pairs)
            exposed.update(f.subject for f in q.facts)
            if q.op in ("define", "recognize"):
                definitions[q.op].add(q.facts[0].subject)
            if q.op in ("verify", "unknown"):
                truth["sample"][labels.index(text.split("\n< ")[1])] += 1
            if count:
                out.write("\n")
            out.write(text + "\n")
            count += 1
    both = definitions["define"] & definitions["recognize"]
    return {"size": count, "defined_and_recognized": len(both), "local": len(local),
            "rare_cards": len(tail), "rare_local": len(tail & local), "rare_eligible": len(eligible & tail),
            "rare_both": len(tail & both), "rare_names": len(targets & exposed), "rare_inventory": len(targets),
            "rare_train": len(targets & {f.subject for q, _, _ in train for f in q.facts})}


def report(db, folder, stages):
    tables = defaultdict(Counter)
    operations = sorted({op for f in db.facts for op in applicable(f, db)})
    with gzip.open(folder / "facts.jsonl.gz", "wt", encoding="utf-8") as facts:
        for f in db.facts:
            wanted = applicable(f, db)
            reason = db.blocked.get(f.key)
            hits = {k: [op for op in wanted if (f.key, op) in stages[k]] for k in STAGES}
            data = dict(**asdict(f), key=f.key, required=wanted, blocked=reason, **hits)
            facts.write(json.dumps(data, ensure_ascii=False) + "\n")
            for op in operations:
                row = tables[f.domain, op, f.source]
                if op not in wanted:
                    row["inapplicable"] += 1
                elif reason:
                    if reason == "reserved passage":
                        row["reserved"] += 1
                    elif reason in ("generic gloss", "unverified variant"):
                        row["excluded"] += 1
                    else:
                        row["missing"] += 1
                else:
                    row["applicable"] += 1
                    for k in STAGES:
                        if op in hits[k]:
                            row[k] += 1
    totals = defaultdict(Counter)
    for keys, values in tables.items():
        totals[keys].update(values)
        totals[keys[0], keys[1], "*"].update(values)
        for i in range(len(keys)):
            totals[tuple(k if i == j else "*" for j, k in enumerate(keys))].update(values)
        totals["*", "*", "*"].update(values)
    with (folder / "coverage.csv").open("w", encoding="utf-8", newline="") as file:
        out = csv.writer(file)
        columns = ("inapplicable", "missing", "reserved", "excluded", "applicable", *STAGES)
        out.writerow(("lang", *DIMENSIONS, *columns))
        for keys, row in sorted(totals.items()):
            out.writerow((db.lang.code, *keys, *(row[k] for k in columns)))
    return dict(totals["*", "*", "*"])


def combine(folder, results):
    """Make the denominators and every unsampled obligation easy to filter."""
    with (folder / "coverage.csv").open("w", encoding="utf-8", newline="") as out:
        rows = csv.writer(out)
        for i, result in enumerate(results):
            with (folder / result["lang"] / "coverage.csv").open(encoding="utf-8", newline="") as file:
                reader = csv.reader(file)
                header = next(reader)
                if not i:
                    rows.writerow(header)
                rows.writerows(reader)
    with (folder / "gaps.csv").open("w", encoding="utf-8-sig", newline="") as out:
        rows = csv.writer(out)
        rows.writerow(["lang", "domain", "operation", "key", "reason"])
        for result in results:
            code = result["lang"]
            with gzip.open(folder / code / "facts.jsonl.gz", "rt", encoding="utf-8") as file:
                for f in map(json.loads, file):
                    for op in f["required"]:
                        if op in f["sample"]:
                            continue
                        reason = f["blocked"] or next((label for stage, label in (
                            ("train", "sample budget"), ("valid", "validation"), ("probe", "probe"),
                            ("available", "release selection"))
                            if op in f[stage]), "uncovered")
                        rows.writerow([code, f["domain"], op, f["key"], reason])


def audit(lang, seed, folder, budget, full=False):
    folder.mkdir()
    db = inventory(lang)
    save(folder / "catalog.json", catalog(db))
    stages = defaultdict(set)
    train, stats, truth = split(db, seed, folder, stages, full)
    draw = sample(train, budget, db, seed, stages, folder, truth)
    result = dict(lang=lang.code, seed=seed, profile="full" if full else "release",
                  inventory=census(db), records=stats,
                  sample=draw, truth={k: [v[i] for i in range(3)] for k, v in truth.items()},
                  coverage=report(db, folder, stages), concepts=concepts(db, folder, stages))
    save(folder / "summary.json", result)
    return result
