"""Trace released NSM record types through the actual rows of a training run.

A pack keeps compact arrays, no token tensors or text. The main loss reads
every record token after the row opener, including its separator. Chat and
live families supervise only answer spans. Appending a family to padding
never changes the targets of an earlier record.
"""
from collections import Counter, defaultdict

import numpy as np


class Rows:
    """Positions relative to one packing call, remapped as the trainer mixes rows."""

    def __init__(self):
        self.parts = []
        self.extra = []

    def packed(self, recs, chosen, sizes, order, rows, answer_only):
        kinds = {}
        ids = np.fromiter((kinds.setdefault(recs[i].type, len(kinds)) for i in order),
                          dtype=np.int32, count=len(order))
        answers = np.fromiter((sum(b - a for a, b, _ in chosen[i][1]) for i in order),
                              dtype=np.int32, count=len(order))
        self.parts.append((rows, list(kinds), ids, answers if answer_only else sizes[order], answers))

    def whole(self, rows, types, targets, answers):
        """Records read whole in the rows `rows` (the corpus's long records: `data.Long`):
        every token a target, `answers` of them in answer spans."""
        kinds = {}
        ids = np.fromiter((kinds.setdefault(t, len(kinds)) for t in types), dtype=np.int32, count=len(types))
        self.parts.append((rows, list(kinds), ids, targets, answers))

    def remap(self, positions):
        """Map old to new row numbers. A removed row stays removed."""
        for rows, *_ in self.parts:
            kept = (rows >= 0) & (rows < len(positions))
            rows[~kept] = -1
            rows[kept] = positions[rows[kept]]

    def extend(self, other, offset=0):
        for part in other.parts:
            rows = part[0]
            rows[rows >= 0] += offset
            self.parts.append(part)

    def replace(self, places):
        for rows, *_ in self.parts:
            rows[np.isin(rows, places)] = -1

    def live(self, row, kind, rec):
        self.extra.append((row, kind, sum(b - a for a, b, _ in rec.answers)))

    def count(self, totals, start, stop):
        """Charge packed once per window and trained only for steps completed."""
        for rows, kinds, ids, targets, answers in self.parts:
            read = (rows >= start) & (rows < stop)
            for name, mask, weights in (("packed", rows >= 0, None), ("trained", read, None),
                                        ("supervised_tokens", read, targets), ("answer_tokens", read, answers)):
                if name == "packed" and start:
                    continue
                counts = np.bincount(ids[mask], weights=None if weights is None else weights[mask])
                for kind, n in zip(kinds, counts):
                    totals[kind][name] += int(n)
        for row, kind, n in self.extra:
            if not start:
                totals[kind]["packed"] += 1
            if start <= row < stop:
                totals[kind].update(trained=1, supervised_tokens=n, answer_tokens=n)


class Coverage:
    def __init__(self, languages, tokenized, fit, previous=None, *, partial=False, published_train=None):
        self.inventory = defaultdict(Counter)
        for stats in languages:
            for kind, n in stats["types"].items():
                self.inventory[kind]["published"] += n
            for kind, counts in stats.get("groups", {}).items():
                self.inventory[kind]["generated"] += counts["generated"]
        for kind, n in (published_train or {}).items():
            self.inventory[kind]["published_train"] = n
        for name, records in (("tokenized", tokenized), ("fit", fit)):
            for kind, n in Counter(r.type for r in records).items():
                self.inventory[kind][name] = n
        self.partial = partial
        self.totals = defaultdict(Counter)
        if previous is not None:
            self.partial = previous["partial"]
            for kind, counts in previous["counts"].items():
                self.totals[kind].update(counts)
        self.begin()

    def begin(self, start=0):
        self.rows = Rows()
        self.start = self.stop = start
        return self.rows

    def checkpoint(self):
        if self.stop > self.start:
            self.rows.count(self.totals, self.start, self.stop)
            self.start = self.stop
        return dict(partial=self.partial, counts={k: dict(v) for k, v in self.totals.items()})

    def report(self):
        self.checkpoint()
        fields = ("published", "published_train", "tokenized", "fit", "packed", "trained",
                  "supervised_tokens", "answer_tokens")
        types = {k: {**dict.fromkeys(fields, 0), **self.inventory[k], **self.totals[k]}
                 for k in sorted(self.inventory.keys() | self.totals.keys())}
        return dict(partial=self.partial, types=types,
                    unused=[k for k, v in types.items()
                            if (v["published_train"] or v["tokenized"]) and not v["supervised_tokens"]])
