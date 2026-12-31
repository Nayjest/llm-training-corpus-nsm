"""The check of the structured records (`CHECKS["structured"]`): each
record read back from its text alone and every question answered again.

The data is read by `nsm.structured_read`, never by the writers. Its
columns are matched to a schema of schemas.yaml by the names the data
gives them: English identifiers, or the language's headers. Then every
question the language can ask of that table — of any column, row and
value the text holds — is worded and answered from the parsed rows, and
the record's question must be one of them and its answer the one the
rows give. The record must also keep the corpus format's rules: no
empty line, no space at a line's end, no more than the cap.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache

from nsm import chat
from nsm import structured_read as sr
from nsm.core import names as roster
from nsm.core.structured import read as R
from nsm.core.structured.world import CAP, FORMATS, SCHEMAS, header

WORDS = {"person", "pet", "city", "object", "colour", "word", "day", "skill", "shop", "pair"}


@cache
def _forms(code: str) -> dict[str, list[tuple[dict, str]]]:
    """Every word a cell may hold → its forms and gender: the names, the
    things, the cities, the pets, the shops, the days."""
    from nsm.core.realize import Language
    lang = Language.load(code)
    out: dict[str, list[tuple[dict, str]]] = {}
    for pool in roster.pools(lang):
        for g, entries in [*pool.first.items(), *pool.rare.items()]:
            for e in entries:
                forms = {"nom": e["name"], **{k: v for k, v in e.items() if k in roster.CASES}}
                out.setdefault(e["name"], []).append((forms, g))
    for table in (lang.objects, lang.geography["cities"], lang.pet_names, lang.org_names):
        for forms in table.values():
            out.setdefault(forms["nom"], []).append((forms, forms.get("gender", "")))
    days = lang.calendar["days"]
    for i, day in enumerate(days["nom"]):
        out.setdefault(day, []).append(({c: days[c][i] for c in days}, ""))
    return out


def forms_of(lang, text: str) -> list[tuple[dict, str]]:
    return _forms(lang.code).get(text, [({"nom": text}, "")])


def shown(v) -> str:
    """A cell as the text writes it: JSON's true as `true`, 34 as «34»."""
    if isinstance(v, bool):
        return "true" if v else "false"
    return ", ".join(v) if isinstance(v, list) else str(v)


def number(text: str) -> int | None:
    return int(text) if re.fullmatch(r"-?\d+", text) else None


def _frame(frame: str, slots: dict[str, str]) -> re.Pattern:
    """A lead's frame as a pattern: its slots any text, or one of the
    words given."""
    out, last = [], 0
    for m in re.finditer(r"\{(\w+)\}", frame):
        out += [re.escape(frame[last:m.start()]), f"(?P<{m.group(1)}>{slots.get(m.group(1), '.+?')})"]
        last = m.end()
    return re.compile("^" + "".join(out + [re.escape(frame[last:])]) + "$")


def lead_of(lang, line: str) -> tuple[bool, list[str]] | None:
    """Whether the line is a lead the language says, and the columns it
    names (a list whose lines name none)."""
    w = lang.structured
    titles = "|".join(re.escape(t) for s in w["schemas"].values() for t in s["title"])
    files = "|".join(re.escape(f) for s in w["schemas"].values() for f in s["file"])
    exts = "|".join(sorted({f.ext for f in FORMATS.values()}))
    for frame in w["named"]:
        m = _frame(frame, {"title": titles}).match(line)
        if m:
            return True, m.group("columns").split(", ")
    for frame in [*w["leads"]["any"], *w["leads"]["table"], *w["leads"]["list"]]:
        if _frame(frame, {"title": titles, "file": files, "ext": exts}).match(line):
            return True, []
    return None


def schemas_of(lang, data: sr.Data, named: list[str]) -> list[tuple[str, list[str]]]:
    """The schemas whose columns the data names, each with the columns'
    identifiers in the data's order, the key first."""
    w = lang.structured
    names = named or data.names
    out = []
    for s in SCHEMAS.values():
        ids = [c.id for c in s.columns]
        heads = {header(w, s.id, c): c for c in ids}
        if w.get("lower"):
            heads |= {h.lower(): c for h, c in heads.items()}
        mapped = [n if n in ids and data.fmt in ("json", "yaml", "csv", "tsv") else heads.get(n)
                  for n in names]
        if data.fmt in ("md_headings", "md_list") and names and names[0] == "":
            mapped[0] = s.key
        if None not in mapped and mapped[0] == s.key and len(set(mapped)) == len(mapped):
            out.append((s.id, mapped))
    return out


@dataclass(frozen=True, slots=True)
class Asked:
    """A question the language asks of a table, its answer, and what it
    asks: the kind (`op`), the column, the rows a count or a filter finds."""
    q: str
    a: str
    op: str
    column: str
    found: tuple[int, ...]


def asks(lang, schema: str, ids: list[str], names: list[str], rows: list[list], fmt: str,
         own: bool = False):
    """Every (question, answer) the language can say of the table."""
    s = SCHEMAS[schema]
    field = fmt in ("json", "yaml")
    yes_text = "true" if fmt in FORMATS and FORMATS[fmt].data else lang.structured["values"]["yes"]
    text = [[shown(v) for v in row] for row in rows]
    kinds = [s.column(c).kind for c in ids]
    keys = [r[0] for r in text]
    out: list[tuple[str, str]] = []

    def add(op, column=-1, row=-1, value=-1, n=0, found=None, yes=None, total=None):
        words = {"column": names[column] if column >= 0 else "", "n": str(n)}
        if found is not None:
            words["rows"] = R.joined(lang, [keys[j] for j in found]) if found else ""
        if row >= 0:
            words["row"] = keys[row]
        if op == "yes":
            words["value"] = yes_text
        elif value >= 0:
            words["value"] = text[value][column]
        if total:
            words["total"], words["steps"] = total
        row_forms = forms_of(lang, keys[row]) if row >= 0 else [({}, "")]
        value_forms = forms_of(lang, words["value"]) if value >= 0 and op != "yes" else [({}, "")]
        for rf, g in row_forms:
            for vf, _ in value_forms:
                slots = R.Slots(schema, ids[column] if column >= 0 else "", op, field, words,
                                {"row": rf, "value": vf}, len(found or ()), g, yes, own)
                out.extend(Asked(q, a, op, slots.column, tuple(found) if found is not None else ())
                           for q, a in R.phrased(lang, slots))

    rr = range(len(rows))
    words = [c for c in range(1, len(ids)) if kinds[c] in WORDS]
    numbers = [c for c in range(1, len(ids)) if kinds[c] == "number"]
    flags = [c for c in range(1, len(ids)) if kinds[c] == "yesno"]
    for c in words + numbers:
        for r in rr:
            add("lookup", c, r, r)
    add("count_all", found=list(rr))
    for c in words:
        for v in {text[r][c]: r for r in rr}.values():
            hits = [r for r in rr if text[r][c] == text[v][c]]
            add("count", c, value=v, found=hits)
            add("equal", c, value=v, found=hits)
    for c in flags:
        hits = [r for r in rr if text[r][c] == yes_text]
        if hits:
            add("equal", c, value=hits[0], found=hits)
        for r in rr:
            add("yes", c, r, yes=text[r][c] == yes_text)
    for c in numbers:
        values = [number(t[c]) for t in text]
        for n in sorted(set(values)):
            add("more", c, n=n, found=[r for r in rr if values[r] > n])
            add("less", c, n=n, found=[r for r in rr if values[r] < n])
        if s.column(ids[c]).adds and len(rows) > 1:
            add("sum", c, total=(str(sum(values)), " + ".join(map(str, values)) + f" = {sum(values)}"))
        for op, pick in (("most", max), ("least", min)):
            if len(rows) > 1 and values.count(pick(values)) == 1:
                r = values.index(pick(values))
                add(op, c, r, r)
    for c in words + numbers:
        for r in rr:
            for v in {text[j][c]: j for j in rr}.values():
                add("yesno", c, r, v, yes=text[r][c] == text[v][c])
    if "price" in ids and "count" in ids:
        p, k = ids.index("price"), ids.index("count")
        for r in rr:
            a, b = number(text[r][p]), number(text[r][k])
            add("times", row=r, total=(str(a * b), f"{a} × {b} = {a * b}"))
    return out


def problems(lang, text: str, table: list | None = None) -> list[str]:
    """What is wrong with one record, read from its text alone; a record
    whose answer is a block of data is `structured_change`'s. `table`,
    where given, gets every question of the table read back, with its
    schema (`nsm.guess` reads it)."""
    lines = text.split("\n")
    from nsm import structured_repair
    if structured_repair.asks_repair(lang, next((line[2:] for line in lines if line.startswith("> ")), "")):
        return structured_repair.problems(lang, text)
    if any(line.startswith("< ") and chat.opens_block(line[2:]) for line in lines):
        from nsm import structured_change
        return structured_change.problems(lang, text)
    bad = [f"«{line}»: an empty line or a space at its end" for line in lines
           if not line.strip() or line != line.rstrip()]
    if len(text) > CAP:
        bad.append(f"{len(text)} characters, over the cap of {CAP}")
    turns = [i for i, line in enumerate(lines) if line.startswith(("> ", "< "))]
    data = [i for i in range(len(lines)) if i not in turns]
    if not data or data != list(range(data[0], data[-1] + 1)):
        return bad + ["no data, or data in two places"]
    pairs = [(lines[i][2:], lines[j][2:]) for i, j in zip(turns, turns[1:])
             if lines[i].startswith("> ") and lines[j].startswith("< ")]
    if len(pairs) < 2 or len(pairs) * 2 != len(turns):
        return bad + ["not two to four questions, each answered"]
    block = [lines[i] for i in data]
    lead = lead_of(lang, block[0])
    named = lead[1] if lead else []
    block, tag = sr.unfenced(block[1:] if lead else block)
    try:
        d = sr.read(block)
        if d.fmt in ("md_list", "md_numbered", "html_list") and not d.names:
            if not named:
                return bad + ["a list whose lines name no column, and no lead that names them"]
            d.rows = [sr.cells(line, len(named)) for line in d.rows]
    except sr.Unread as e:
        from nsm.structured_text import read_text
        d = None if lead or tag is not None else read_text(lang, block)
        if d is None:
            return bad + [f"the data does not read: {e}"]
    if d.fmt == "text":             # people told in sentences: only what people ask of them
        options = [("people", d.names)]
    elif tag and tag != FORMATS[d.fmt].fence:
        bad.append(f"a fence tagged {tag} around {d.fmt}")
    if d.fmt != "text":
        options = schemas_of(lang, d, named)
    if not options:
        return bad + [f"no schema has the columns {named or d.names}"]
    said: dict[str, set[str]] = {}
    for schema, ids in options:
        names = [header(lang.structured, schema, c) for c in ids] if named else d.names
        if d.fmt == "text":
            names = [header(lang.structured, schema, c) for c in ids]
        for x in asks(lang, schema, ids, names, d.rows, d.fmt, d.fmt == "text"):
            said.setdefault(x.q, set()).add(x.a)
            if table is not None:
                table.append((schema, x))
    for q, a in pairs:
        if q not in said:
            bad.append(f"«{q}» is no question the language asks of this table")
        elif a not in said[q]:
            bad.append(f"«{q}» answered «{a}», the rows give {sorted(said[q])}")
    return bad


def check(lang) -> list[str]:
    from nsm.core import structured
    found = []
    for _, text in structured.records(lang):
        found += [f"structured: {p}\n{text}" for p in problems(lang, text)]
    return found
