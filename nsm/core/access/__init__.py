"""Standalone access to finite facts with a bounded release mix."""

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import cache
import re

from nsm.core import geography, infer, meaning
from .inventory import inventory, prime_keys
from .plan import Query, stable
from .questions import queries
from .selection import select
from .solve import solve


def problems(lang):
    """Language resources required even for a small sample."""
    from .plan import FRAMES
    data = lang.access
    if not data:
        return ["access: missing language data"]
    missing = {frame for pair in FRAMES.values() for frame in pair} - data["ask"].keys()
    errors = [f"access: missing question {k}" for k in sorted(missing)]
    if set(data["prime"]) != set(prime_keys().values()):
        errors.append("access: incomplete prime inventory")
    for k, (word, text) in data["prime"].items():
        if text.count("[") != 1 or text.count("]") != 1 or f"[{word.lower()}]" not in text.lower():
            errors.append(f"access: bad prime example for {k}")
    if set(data["parts"]) != set(infer.domain("access")["counts"]):
        errors.append("access: missing or unused anatomy forms")
    if len(set(data["special"]["truth"])) != 3:
        errors.append("access: need three distinct truth values")
    return errors


@dataclass(slots=True)
class Record:
    query: Query
    ids: frozenset[str]
    tags: frozenset[str]
    draw: str


@cache
def vocabulary(code):
    """Include the words of the frames, all options and all examples."""
    from nsm import concepts
    regular = meaning.Language.load(code).access.get("regular_forms")
    index = defaultdict(set)
    for e in meaning.entries(code):
        for word in (e.word, *e.also):
            term = word.lower()
            if regular:
                term = term.removeprefix("to ")
            head, _, tail = term.partition(" ")
            for form in concepts.forms(head) if regular else (head,):
                index[form].add((tail, "card:" + e.id))
    return index


def scene_ids(q):
    """Direct world references, excluding quoted words and reused definitions.

    The coupling audit asks which packs use a concept in a situation.
    Reciting a dictionary entry, listing words and repeating a passage
    from another pack do not give it a new situation.
    """
    ids = set()
    cards = meaning.concepts().cards
    for f in q.facts:
        r, a, b = f.relation, f.subject, f.value
        if f.source in ("geography", "geo_chain") and r != "member":
            if r in geography.AXES:
                ids.update(("geography:direction", "geography:" + r))
            else:
                ids.add("geography:river" if r in ("flows", "into") else "geography:" + r)
        elif f.source == "history":
            ids.update("history:" + k[6:] for k in (a, b) if k.startswith("event:"))
        elif f.source == "calendar":
            group = b if r == "member" else a.split(":")[0]
            ids.add("card:" + group.removesuffix("s"))
            if r == "season":
                ids.add("card:season")
        elif f.source == "steps":
            ids.update(("steps:" + a.split(":")[1], "steps:tools" if r == "tool" else "steps:plan"))
        elif f.source == "jobs":
            ids.add("people:" + a)
        elif f.source == "explain":
            ids.update("explain:" + k.split(":")[1] for k in (a, b))
        elif f.source == "estimate":
            ids.add("estimate:" + a)
        elif f.source in ("science", "anatomy", "objects", "measure"):
            ids.update("card:" + k for k in (a, b.removeprefix("sci_")) if k in cards)
        elif f.relation == "evaluate":
            ids.add("access:" + a[6:])
    return ids


def ids_of(db, q, text):
    cards = meaning.concepts().cards
    ids = scene_ids(q)
    index = vocabulary(db.lang.code)
    lower = text.lower()
    for hit in re.finditer(r"[\w'-]+", lower):
        for tail, cid in index.get(hit.group(), ()):
            if not tail or lower.startswith(" " + tail, hit.end()):
                ids.add(cid)
    for f in q.facts:
        for k in (f.subject, f.value):
            if k.startswith("role:"):
                k = k.rsplit(":", 1)[-1]
            if k in cards:
                ids.add(f"card:{k}")
        ids.update(f"card:{k}" for k in db.dependencies.get(f.value, ()) if k in cards)
    for item in q.args:
        if isinstance(item, str):
            k = item.rsplit(":", 1)[-1]
            if k in cards:
                ids.add(f"card:{k}")
    return frozenset(ids)


def tags_of(q):
    tags = set()
    for f in q.facts:
        if f.relation == "color":
            tags.add(f"{f.subject}:{f.value}")
    # Reversed questions and all wordings stay together. For products,
    # even the same factors in a different language or order stay together.
    held = False
    if q.mode == "product":
        pair = tuple(sorted((int(q.facts[0].value), q.args[0])))
        held = stable("anatomy", pair) % 8 == 0
    elif q.mode == "possible":
        pair = tuple(sorted(t.subject for t in q.facts))
        held = stable("hidden", pair) % 10 == 0
    else:
        f = q.facts[0]
        if f.relation in geography.AXES or f.relation in ("long", "heavy", "earlier_event"):
            held = stable("comparison", sorted((f.subject, f.value))) % 10 == 0
        elif q.mode == "larger":
            held = stable("compare counts", sorted(t.subject for t in q.facts)) % 10 == 0
        elif q.mode == "mask":
            held = stable("gap", f.value) % 10 == 0
        elif q.mode == "list" and q.args[1] >= 5:
            held = stable("list", q.args) % 10 == 0
        elif f.relation == "scene":
            role = f.subject.split(":")[-1]
            canonical = infer.domain("access")["scene_aliases"].get(role, role)
            held = stable("scene", canonical) % 10 == 0
    tags.add("access:validation" if held else "access:practice")
    return frozenset(tags)


def schedule(db, seed=0):
    """Round robin over domain and operation, including the tail of small areas."""
    pools = defaultdict(list)
    for q in queries(db, seed):
        pools[q.op, q.domain].append(q)
    order = deque()
    for key in sorted(pools):
        bucket = pools[key]
        bucket.sort(key=lambda q: stable(seed, q.key, q.prompt))
        order.append(bucket)
    while order:
        bucket = order.popleft()
        yield bucket.pop()
        if bucket:
            order.append(bucket)


def render(db, q):
    return f"> {q.prompt}\n< {solve(db, q)}"


def generate(db, seed=0, *, full=True, available=None):
    candidates = list(schedule(db, seed))
    if available is not None:
        available.update((f.key, q.op) for q in candidates for f in q.facts)
    selected = {} if full else select(db, candidates, seed)
    for q in candidates:
        if not full and q is not selected.get(q.prompt):
            continue
        text = render(db, q)
        record = Record(q, ids_of(db, q, text), tags_of(q), f"access:{stable(q.key, q.prompt):016x}")
        yield record, text


def iter_records(lang):
    yield from generate(inventory(lang), full=False)


def records(lang):
    return list(iter_records(lang))


def made():
    # The concept usage report samples direct world uses only. Like
    # other word records, one language represents the shared sources.
    db = inventory(meaning.Language.load(meaning.Language.available()[0]))
    return [r.query for r, _ in generate(db, full=False) if scene_ids(r.query)]
