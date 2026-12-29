"""Rotate through every member before spending more draws on common examples."""

from collections import defaultdict
from random import Random

from nsm.core import calendar
from .plan import CALENDAR, Query


def lists(db, valid, seed):
    groups = defaultdict(list)
    filters = defaultdict(list)
    for f in valid:
        if f.relation == "member":
            groups[f.value].append(f)
        if (f.relation, f.value) in db.filters:
            filters[f.relation, f.value].append(f)
    for (r, parent), edges in filters.items():
        # Two sources for the same fact never count as two answers.
        rng = Random(f"filtered:{r}:{parent}:{seed}")
        rng.shuffle(edges)
        pool = {db.labels[f.subject].lower(): f for f in edges}
        if len(pool) < 2:
            continue
        remaining = list(pool.values())
        while remaining:
            n = min(len(remaining), 4)
            batch, remaining = remaining[:n], remaining[n:]
            if n == 1:
                batch.append(next(x for x in pool.values() if x != batch[0]))
            if r == "season":
                order = calendar.months_of(int(parent.split(":")[1]))
                batch.sort(key=lambda f: order.index(int(f.subject.split(":")[1])))
            prompt = db.lang.access["filter"][r].format(x=db.labels[parent], n=len(batch))
            yield Query("filtered_list", prompt, tuple(batch), "filter", (r, parent, len(batch)))
            # Keep each source's evidence in the audit even where an object
            # and a card agree. Duplicate texts still enter a release once.
            for i, member in enumerate(batch):
                for edge in edges:
                    if db.labels[edge.subject] == db.labels[member.subject] and edge != member:
                        proof = (*batch[:i], edge, *batch[i + 1:])
                        yield Query("filtered_list", prompt, proof, "filter", (r, parent, len(batch)))
    spec = db.lang.access["special"]
    ask = db.lang.access["ask"]
    for key, members in groups.items():
        labels = db.lang.access["groups"][key]
        rng = Random(f"access:{key}:{seed}")

        def draw(prompt, size, items, prefix=""):
            chosen = items[:size]
            if key in CALENDAR:
                chosen.sort(key=lambda f: int(f.subject.split(":")[1]))
            return Query("list", prompt, tuple(chosen), "list", (key, size, prefix))

        if key in CALENDAR:
            for t in spec[key]:
                yield Query("ordered", t, tuple(members), "ordered", (key,))
        rng.shuffle(members)
        size = min(3, len(members))
        title = labels[-1]
        yield draw(ask["single"][0].format(x=title), 1, members)
        for t in ask["few"]:
            yield draw(t.format(x=labels[0]), size, rng.sample(members, size), None)
        if key not in CALENDAR:
            for t in spec.get(key, ()):
                yield draw(t, 3, rng.sample(members, 3))

        def numbered(items, n, prefix=""):
            forms = ask["initial" if prefix else "list"]
            noun = labels[0 if n >= int(spec["many"][0]) else -1]
            return draw(rng.choice(forms).format(n=n, x=noun, a=prefix), n, items, prefix)

        for n in range(2, min(len(members), 10) + 1):
            yield numbered(rng.sample(members, n), n)
        pools = defaultdict(list)
        for f in members:
            prefix = db.labels[f.subject][0] if f.source == "names" else ""
            pools[prefix].append(f)
        for initial, group in pools.items():
            rng.shuffle(group)
            while group:
                size = min(len(group), rng.randint(4, 9))
                batch, group = group[:size], group[size:]
                if size == 1:
                    if len(pools[initial]) == 1:
                        yield numbered(batch + [rng.choice([x for x in members if x != batch[0]])], 2)
                        break
                    batch.append(next(x for x in pools[initial] if x != batch[0]))
                yield numbered(batch, len(batch), initial)
