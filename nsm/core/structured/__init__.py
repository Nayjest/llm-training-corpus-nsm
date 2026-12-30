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

from nsm.core.structured.world import FORMATS, SCHEMAS

# the parts of a language's structured.yaml, and what each must name
LEADS = ("any", "table", "list")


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
            if c.kind in ("word", "colour"):
                words = values.get(c.words or (c.id if c.kind == "word" else c.kind))
                if words is None:
                    found.append(f"structured: values for {s.id}.{c.id} missing")
                elif c.of:
                    found += [f"structured: values {s.id}.{c.id} lack «{v}»" for v in c.of
                              if v not in words]
    found += [f"structured: leads lack {k}" for k in LEADS if k not in w["leads"]]
    found += [f"structured: formats lack {f}" for f in FORMATS if not w["formats"].get(f)]
    return found

