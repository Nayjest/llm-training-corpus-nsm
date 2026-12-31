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
    found += [f"structured: repair lacks {k}" for k in ("valid", "wrong", "python", "fix", "fill", "yes", "no",
                                                         "no_bare", "nth", "values", "columns", "causes", "ways")
              if not repair.get(k)]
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


def iter_records(lang):
    """Each record and its text, family by family in a fixed order; a
    text said twice once only. None where the language has no
    structured.yaml."""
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


def made() -> tuple:
    """Every record, the same in every language, as the concept count
    reads them."""
    from nsm.core.structured import convert, read, repair, transform
    return (*read.made(), *transform.made(), *convert.made(), *repair.made())


def records(lang) -> list:
    return list(iter_records(lang))
