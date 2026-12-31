"""Structured records: tables, lists and files of data in twelve formats
(docs/proposals/formats.md).

A record draws a small world, rows of facts the corpus already knows
(`world`), writes it in a format and a style (`write`), and asks of it;
every answer is computed from the drawn rows, and `nsm.validate` parses
the text with readers of its own and finds each answer again.

The language-neutral part — schemas, columns, value kinds, formats and
their styles, sizes, hold-outs — is `schemas.yaml`; the words of each
language are its `structured.yaml`: the names of the columns, the words
of the values, a schema's file name and title, the leads, the names of
the formats.
"""

from __future__ import annotations

from nsm.core.structured import world
from nsm.core.structured.world import FORMATS, SCHEMAS, WORDS

# the parts of a language's structured.yaml, and what each must name
LEADS = ("any", "table", "list")
TRANSFORM = ("quote", "orders", "sort_rows", "sort_keys", "align", "align_right", "add_total",
             "add_text", "facts", "drop", "rename", "select", "filter")
READ = ("in_column", "in_row", "and", "answers", "counts", "lookup", "count_all", "count", "equal",
        "more", "less", "sum", "most", "least", "yesno", "times")
COUNTS = ("rows", "people", "things")       # a count in words, 0 to 9


def problems(lang) -> list[str]:
    """What the language's structured.yaml lacks: a column's header, a
    word of a value, a schema's file name or title, a lead, a format's
    name; none for a language with no file."""
    w = lang.structured
    if not w:
        return []
    found = []
    for key in ("columns", "values", "schemas", "leads", "named", "formats"):
        if key not in w:
            found.append(f"structured: {key} missing")
    if found:
        return found
    values = w["values"]
    for word in ("yes", "no"):
        if not values.get(word):
            found.append(f"structured: values {word} missing")
    for s in SCHEMAS.values():
        if s.id not in w["schemas"]:
            found.append(f"structured: schema {s.id} missing")
            continue
        own = w["schemas"][s.id]
        found += [f"structured: schema {s.id} lacks {k}" for k in ("file", "title") if not own.get(k)]
        for c in s.columns:
            if c.id not in w["columns"]:
                found.append(f"structured: column {c.id} missing")
            if c.kind in ("word", "colour", "pair"):
                words = values.get(c.words or (c.id if c.kind == "word" else c.kind))
                if words is None:
                    found.append(f"structured: values for {s.id}.{c.id} missing")
                elif not c.of and len(words) < WORDS:
                    found.append(f"structured: values for {s.id}.{c.id}: fewer than {WORDS}")
                elif c.of:
                    found += [f"structured: values {s.id}.{c.id} lack «{v}»" for v in c.of
                              if v not in words]
    found += [f"structured: leads lack {k}" for k in LEADS if k not in w["leads"]]
    read = w.get("read", {})
    found += [f"structured: read lacks {k}" for k in READ if not read.get(k)]
    found += [f"structured: transform lacks {k}" for k in TRANSFORM if not w.get("transform", {}).get(k)]
    convert = w.get("convert", {})
    found += [f"structured: convert lacks {k}" for k in ("plain", "with_style", "with_columns", "this", "styles")
              if not convert.get(k)]
    found += [f"structured: convert this lacks {f}" for f in FORMATS if f not in convert.get("this", {})]
    repair = w.get("repair", {})
    found += [f"structured: repair lacks {k}" for k in ("valid", "check", "wrong", "python", "fix", "fill", "yes",
                                                         "no", "no_bare", "clean", "found", "found_bare", "in_this",
                                                         "nth", "values", "columns", "causes", "ways")
              if not repair.get(k)]
    found += [f"structured: repair in_this lacks {f}" for f in FORMATS if f not in repair.get("in_this", {})]
    from nsm.core.structured import repair as mistakes
    found += [f"structured: repair causes lack {k}" for ms in mistakes.MISTAKES.values() for k in ms
              if k not in repair.get("causes", {})]
    found += [f"structured: repair ways lack {k}" for k in mistakes.WAYS
              if k not in mistakes.BLOCK_WAYS and k not in repair.get("ways", {})]
    if "total" not in w["columns"]:
        found.append("structured: column total missing")
    found += [f"structured: read counts lack {k}" for k in COUNTS
              if len(read.get("counts", {}).get(k, ())) < 10]
    found += [f"structured: formats lack {f}" for f in FORMATS if not w["formats"].get(f)]
    return found


def iter_records(lang, seed: int | None = None):
    """Each record and its text. Without a `seed`, the release's: family
    by family in a fixed order, a text said twice once only, none where
    the language has no structured.yaml. With a `seed`, a stream that does
    not end (`fresh`)."""
    if seed is not None:
        yield from fresh(lang, seed)
        return
    from nsm.core.structured import convert, read, repair, transform
    if not lang.structured:
        return
    seen = set()
    for family in (read, transform, convert, repair):
        for r in family.made():
            text = family.render(lang, r)
            if text and text not in seen:
                seen.add(text)
                yield r, text


def fresh(lang, seed: int, start: int = 0):
    """Records for training, drawn anew from `seed` and never ending: the
    families in the shares of the release (§8: read 1,000, transform 800,
    convert 800, repair 400), each family's draws numbered from `start`
    on. None shows a hold-out of schemas.yaml (`holds_out`): a draw with a
    seed asks for none, and one that shows one all the same is dropped.
    A text comes once. Two seeds draw different records, and the
    release's records come from neither."""
    from nsm.core.structured import convert, read, repair, transform
    if not lang.structured:
        return
    families = (read, transform, convert, repair)
    weights = [f.RECORDS for f in families]
    credit = [0] * len(families)
    at = [start] * len(families)
    seen: set[str] = set()
    while True:
        # smooth weighted round robin: each family in turn by its share
        credit = [c + w for c, w in zip(credit, weights)]
        k = max(range(len(families)), key=credit.__getitem__)
        credit[k] -= sum(weights)
        family = families[k]
        while True:
            r = family._draw(at[k], seed)
            at[k] += 1
            if r is None or holds_out(r):
                continue
            text = family.render(lang, r)
            if text and text not in seen:
                seen.add(text)
                yield r, text
                break


def holds_out(r) -> bool:
    """Whether a record shows what probe holds out (§7), read off its key
    (its schema, names, size, conversion pair and task–format cells), not
    off the `held` group it was drawn for: a held schema, the held-out
    names, more rows or columns than train has, a held pair, a held cell."""
    from nsm.core.structured import convert, read, repair, transform
    t = r.table
    if r.held or SCHEMAS[t.schema].held or t.held_names:
        return True
    if len(t.rows) >= world.PROBE_ROWS[0] or len(t.columns) >= world.PROBE_COLUMNS:
        return True
    if isinstance(r, convert.Convert):
        return (r.source, r.target) in convert.PAIRS
    if isinstance(r, transform.Transform):
        return any((transform.KIND.get(op.op), r.fmt) in transform.CELLS for op in r.ops)
    if isinstance(r, repair.Repair):
        return (r.mistake, r.fmt) in repair.CELLS
    return any((a.kind, r.fmt) in read.CELLS for a in r.asks)


def made() -> tuple:
    """Every record, the same in every language, as the concept count
    reads them."""
    from nsm.core.structured import convert, read, repair, transform
    return (*read.made(), *transform.made(), *convert.made(), *repair.made())


def records(lang) -> list:
    return list(iter_records(lang))
