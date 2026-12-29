"""Rebuild the complete access inventory pinned by a dataset release."""

from collections import Counter
import hashlib
import json

from nsm.concepts import level_of
from nsm.core import geography
from nsm.core.corpus import Item
from nsm.core.realize import Language
from . import generate, inventory


def expand(db, q):
    """Keep the release allowances for the large drills. Expand the rest."""
    f = q.facts[0]
    if f.source in ("pos", "names") or f.relation in geography.AXES:
        return False
    formal = db.lang.access.get("formal_parts", ())
    if any(t.relation == "count" and t.subject in formal for t in q.facts):
        return False
    if q.op == "context":
        start, size = q.args
        if db.labels[f.value][start:start + size].lower() == db.labels[f.subject].lower():
            return False
    return True


def build(code, seed):
    """One line per distinct text in generator order, including held questions.

    The digest covers the split, the selection policy, the evidence and the
    level used by ordered training. Keep the first proof, as in the audit.
    """
    from nsm import release
    db = inventory(Language.load(code))
    held = release.Held.of(db.lang)
    seen = {}
    rows = bytearray()
    for rec, text in generate(db, seed):
        part = release.split_of(Item(type="access", tags=rec.tags, text=text), held)
        if text in seen:
            if seen[text] != part:
                raise ValueError(f"{code}: access text in two splits: {text}")
            continue
        seen[text] = part
        q = rec.query
        row = [part, expand(db, q), level_of(rec.ids), q.op, q.domain, [f.key for f in q.facts], text]
        rows.extend((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    return bytes(rows), dict(seed=seed, sha256=hashlib.sha256(rows).hexdigest(),
                             records=dict(sorted(Counter(seen.values()).items())))


def pin(code, seed):
    return build(code, seed)[1]
