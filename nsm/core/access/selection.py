"""A bounded mix for ONE_PASS. The exhaustive audit uses the same candidates."""

from collections import Counter, defaultdict, deque

from nsm.core import geography, meaning
from .plan import stable


LIMIT = 4096
CAPS = {"geography": 300, "pos": 96, "names": 48, "definitions": 512, "multiply": 180}


def family(q):
    f = q.facts[0]
    if f.source in ("card", "sense", "deeper", "mention"):
        return "definitions"
    if f.source in ("names", "pos"):
        return f.source
    if f.domain == "geography":
        return "geography"
    if q.op == "multiply":
        return q.op
    return "other"


def select(db, candidates, seed):
    """Keep one target per prompt and sample checks in true/false pairs.

    Small domains and uncommon parts of speech get turns alongside large
    pools. Prefer direct over transitive evidence and give both directions
    of a rare definition the same rank within its area.
    """
    incoming = Counter(k for c in meaning.concepts().cards.values() for k in set(c.needs))
    formal = db.lang.access.get("formal_parts", ())
    special = db.lang.access["special"]
    checks = defaultdict(list)
    buckets = defaultdict(list)
    selected = {}
    for q in candidates:
        f = q.facts[0]
        if any(t.relation == "count" and t.subject in formal for t in q.facts):
            continue
        # Reserve the small prime, calendar and count inventories before
        # larger domains compete for the remaining slots.
        if f.source in ("primes", "judgment") or q.op in ("next", "previous", "ordered") or (
                f.relation == "count" and q.op == "quantity"):
            selected.setdefault(q.prompt, q)
            continue
        if q.op == "context":
            start, size = q.args
            if db.labels[f.value][start:start + size].lower() == db.labels[f.subject].lower():
                continue  # copying the hint requires no inflection
        group = family(q)
        stratum = q.domain
        priority = int(f.source == "chain")
        rank = stable(seed, q.key, q.prompt)
        if group == "definitions":
            priority = int(incoming[f.subject] > 1)
            rank = stable(seed, f.key)
        elif group == "pos":
            stratum = f.value
        elif group == "names":
            stratum = f.value
            priority = int(bool(q.args[2]))
        elif group == "geography":
            stratum = "axis" if f.relation in geography.AXES else f.relation
        elif q.op == "multiply":
            stratum = f.subject
            priority = int(q.args[0] != 3)
        if q.mode == "list" and q.prompt in special.get(f.value, ()):
            priority = -1
        batch = [q]
        if q.op == "verify":
            batch = checks[q.mode, q.facts]
            batch.append(q)
            if len(batch) < 2:
                continue
            del checks[q.mode, q.facts]
        buckets[group, q.op, stratum].append((priority, rank, batch))

    if checks or len(selected) > LIMIT:
        raise ValueError("unpaired verification or oversized reserved inventory")
    queue = deque()
    for key in sorted(buckets):
        bucket = buckets[key]
        bucket.sort(key=lambda row: row[:2], reverse=True)
        queue.append((key[0], bucket))
    totals = Counter()
    while queue and len(selected) < LIMIT:
        group, bucket = queue.popleft()
        if totals[group] >= CAPS.get(group, LIMIT):
            continue
        while bucket:
            _, _, batch = bucket.pop()
            if len(batch) + len(selected) > LIMIT:
                continue
            # A geography definition spends both allowances.
            limits = {group}
            if batch[0].domain == "geography":
                limits.add("geography")
            if any(totals[k] + len(batch) > CAPS.get(k, LIMIT) for k in limits):
                continue
            if any(q.prompt in selected for q in batch):
                continue
            for q in batch:
                selected[q.prompt] = q
                totals.update(limits)
            break
        if bucket:
            queue.append((group, bucket))
    return selected
