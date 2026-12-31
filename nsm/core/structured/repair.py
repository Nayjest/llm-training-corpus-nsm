"""The `repair` records: data that is valid or broken by exactly one
mistake, half and half; whether it is valid, what is wrong and where, and
the fix as a fenced block (§3.4).

    {
      "name": "Оля",
      "age": 34
      "city": "Львів"
    }
    > Чи правильно записано цей JSON?
    < Ні: після "age": 34 бракує коми.
    > Виправ це.
    < ```json
    ...

The mistakes (`MISTAKES`), each in the formats where it happens:

| mistake | formats |
|---|---|
| comma, quote, trailing, single, bracket | json |
| indent | yaml, md_list (nested) |
| colon | yaml, kv |
| short_row | csv, tsv, md_table, html_table: a row without a value the text before it gives |
| unquoted, open_quote | csv: a value with a comma not in quotes; a quote opened and not closed |
| rule_row | md_table |
| unclosed | html_table, html_list |

An answer says where the mistake is in one of the ways of §3.4 (D8):
`WAYS`, each drawn only where the mistake has what it needs (a row with a
key that has a genitive, a parser's message, a last line). A mistake and
what the text shows of it (`Slip`) are found from the valid text and the
broken one alone, so the validator finds the same from the record.
"""

from __future__ import annotations

import csv
import json
import random
import re
from dataclasses import dataclass, field, replace

from nsm.core.structured import read as R
from nsm.core.structured import world, write
from nsm.core.structured.world import FORMATS, SCHEMAS, Table, Told

RECORDS = 400             # repair records a language (§8)
HELD_EVERY = 10
GROUPS = ("schema", "cell", "size", "names")
CELLS = {tuple(c) for c in world.HELD["cells"]}
MISTAKES = {"json": ("comma", "quote", "trailing", "single", "bracket"), "yaml": ("indent", "colon"),
            "md_list": ("indent",), "kv": ("colon",), "csv": ("short_row", "unquoted", "open_quote"), "tsv": ("short_row",),
            "md_table": ("short_row", "rule_row"), "html_table": ("short_row", "unclosed"),
            "html_list": ("unclosed",)}
# the ways an answer says where the mistake is, and the mistakes each fits
WAYS = {
    "after": {"comma", "trailing", "colon"},
    "between": {"comma"},
    "line": {"unquoted", "open_quote", "comma", "quote", "trailing", "single", "indent", "colon", "short_row", "unclosed"},
    "line_col": {"comma", "quote", "trailing", "single", "indent"},
    "row": {"unquoted", "open_quote", "comma", "quote", "trailing", "single", "indent", "colon", "short_row", "unclosed"},
    "place": {"unquoted", "open_quote", "comma", "quote", "trailing", "single", "indent", "colon", "short_row", "unclosed"},
    "field": {"unquoted", "open_quote", "comma", "quote", "single", "indent", "colon"},
    "quoted": {"unquoted", "open_quote", "comma", "quote", "trailing", "single", "indent", "colon", "short_row", "unclosed"},
    "caret": {"unquoted", "open_quote", "comma", "quote", "trailing", "single", "indent", "colon"},
    "fragment": {"unquoted", "open_quote", "comma", "quote", "single", "indent", "colon", "short_row", "rule_row", "unclosed"},
    "diff": {"unquoted", "open_quote", "comma", "quote", "trailing", "single", "bracket", "indent", "colon", "short_row",
             "rule_row", "unclosed"},
    "edges": {"bracket", "trailing", "short_row"},
    "none": {"bracket", "rule_row"},
    "tool": {"comma", "quote", "trailing", "single", "bracket"},
}
BLOCK_WAYS = ("caret", "diff")
BROKEN = tuple((fmt, m) for fmt, ms in MISTAKES.items() for m in ms)
TEXT_KEY = "city"         # a short row lacks the city, which a sentence gives


@dataclass(frozen=True, slots=True)
class Slip:
    """A mistake and what the text shows of it."""
    kind: str
    line: int                 # the line of the broken data the change is on, from 1
    col: int                  # the place in that line, from 1
    broken_line: str
    fixed_line: str
    row: int = -1             # the record the line is in, from 0; -1 none
    key: str = ""             # the field or column the line is of, as written
    before: str = ""          # the text right before the place: «"age": 34»
    value: str = ""           # the value right before the place: «34»
    after: str = ""           # the text right after: «"city"»
    fragment: str = ""        # what should be there: «"age": 34,»
    message: str = ""         # a JSON parser's message
    pline: int = 0            # where the parser puts it
    pcol: int = 0
    edge: str = ""            # end, last, close: where at the edge it is
    slots: dict = field(default_factory=dict)       # a cause's own: values, columns, tag


@dataclass(frozen=True, slots=True)
class Repair:
    table: Table
    fmt: str
    style: str
    english: bool
    lead: int
    fence: int
    before: bool
    mistake: str              # "" — the data is valid
    at: int                   # which place of the mistake
    plan: str                 # valid, no, wrong, block, python, bare
    way: str
    tagged: bool
    wording: int
    draw: str
    held: str = ""

    @property
    def tags(self) -> frozenset[str]:
        tags = {"structured:repair", f"from:{self.fmt}", f"schema:{self.table.schema}",
                f"kind:{self.mistake or 'valid'}"}
        if self.way:
            tags.add(f"way:{self.way}")
        if self.held:
            tags |= {"structured:held", f"held:{self.held}"}
        return frozenset(tags)


# --- the mistakes ---------------------------------------------------------------

def places(kind: str, fmt: str, style: str, text: str) -> list[tuple[int, str]]:
    """Every place the mistake can go, and the broken text there."""
    out = []
    lines = text.split("\n")
    if kind == "comma":
        out = [text[:m.start()] + text[m.end():] for m in re.finditer(r",(?=\s*\"[a-z_]+\": )", text)]
    elif kind == "trailing":
        out = [text[:m.end(1)] + "," + text[m.end(1):]
               for m in re.finditer(r"([^\s{\[,])(\s*)\}", text)]
    elif kind == "quote":
        out = [text[:m.end() - 1] + text[m.end():] for m in re.finditer(r': "[^"\n]*"', text)]
    elif kind == "single":
        out = [text[:m.start() + 2] + "'" + m.group(1) + "'" + text[m.end():]
               for m in re.finditer(r': "([^"\'\n]*)"', text)]
    elif kind == "bracket":
        out = ["\n".join(lines[:-1]) if len(lines) > 1 and lines[-1] in ("]", "}") else text[:-1]]
    elif kind == "indent":
        pattern = r"^  - [^:]+: " if fmt == "md_list" else r"^ ?[a-z_]+: |^  [a-z_]+: "
        first = {0} | {i for i, line in enumerate(lines) if line.startswith("- ")}
        out = ["\n".join(lines[:i] + [" " + line] + lines[i + 1:]) for i, line in enumerate(lines)
               if re.match(pattern, line) and i not in first]
    elif kind == "colon":
        out = ["\n".join(lines[:i] + [line.replace(": ", ":", 1)] + lines[i + 1:])
               for i, line in enumerate(lines) if re.match(r"^(?:- |  )?[^:\s][^:]*: \S", line)]
    elif kind == "rule_row":
        out = ["\n".join(lines[:1] + lines[2:])]
    elif kind in ("unquoted", "open_quote"):            # a CSV value that holds the separator
        out = [text[:m.start()] + m.group(1) + text[m.end():] if kind == "unquoted"
               else text[:m.end() - 1] + text[m.end():]
               for m in re.finditer(r'"([^"\n]*,[^"\n]*)"', text)]
    elif kind == "unclosed":
        tag = "</td>" if fmt == "html_table" else "</li>"
        out = [text[:m.start()] + text[m.end():] for m in re.finditer(re.escape(tag), text)]
    return [(i, b) for i, b in enumerate(out) if b != text]


def short_row(t: Table, told: Told, fmt: str, text: str, names: list[str], row: int) -> str | None:
    """The data with one row's city left out."""
    c = t.columns.index(TEXT_KEY)
    lines = text.split("\n")
    value = told.human(told.rows[row][c])
    if fmt in ("csv", "tsv"):
        sep = "\t" if fmt == "tsv" else ";" if ";" in lines[0] else ","
        cells = lines[row + 1].split(sep)
        if cells[c] != value:
            return None
        lines[row + 1] = sep.join(cells[:c] + cells[c + 1:])
    elif fmt == "md_table":
        cells = lines[row + 2].split("|")
        if cells[c + 1].strip() != value:
            return None
        lines[row + 2] = "|".join(cells[:c + 1] + cells[c + 2:])
    else:
        cell = f"<td>{value}</td>"
        if lines[row + 2].count(cell) != 1:
            return None
        lines[row + 2] = lines[row + 2].replace(cell, "")
    return "\n".join(lines)


def region(broken: str, fixed: str) -> tuple[int, int, int]:
    """Where the two texts differ: the first place, and the ends of the
    differing parts in the broken text and in the fixed one."""
    n = 0
    while n < min(len(broken), len(fixed)) and broken[n] == fixed[n]:
        n += 1
    m = 0
    while m < min(len(broken), len(fixed)) - n and broken[-1 - m] == fixed[-1 - m]:
        m += 1
    return n, len(broken) - m, len(fixed) - m


def slip(kind: str, fmt: str, broken: str, fixed: str, names: list[str]) -> Slip:
    """What the broken text shows of its mistake, from the two texts."""
    start, _, _ = region(broken, fixed)
    blines, flines = broken.split("\n"), fixed.split("\n")
    line = broken[:start].count("\n") + 1
    if line > len(blines):
        line = len(blines)
    col = start - (broken.rfind("\n", 0, start) + 1) + 1
    if kind in ("indent", "colon"):
        col = len(blines[line - 1]) - len(blines[line - 1].lstrip(" ")) + 1 if kind == "indent" \
            else blines[line - 1].index(":") + 2
    broken_line = blines[line - 1] if kind not in ("rule_row", "bracket") else ""
    fixed_line = flines[line - 1] if kind != "bracket" else flines[-1]
    s = Slip(kind, line, col, broken_line, fixed_line)
    head = broken[:start]
    if kind in ("comma", "trailing"):
        m = re.search(r'"([a-z_]+)": ([^,{\[\n]*?)\s*$', head)
        if m:
            s = replace(s, before=f'"{m.group(1)}": {m.group(2)}', value=m.group(2), key=m.group(1))
        nxt = re.match(r'\s*("[a-z_]+")', broken[start:])
        if nxt:
            s = replace(s, after=nxt.group(1))
        s = replace(s, fragment=s.before + ("," if kind == "comma" else ""))
        if kind == "trailing" and re.match(r"\s*[}\]]", broken[start + 1:]):
            s = replace(s, edge="close")
    if kind in ("quote", "single"):
        m = re.search(r'"([a-z_]+)": ["\']([^"\'\n]*)$', head + broken[start:start + 1])
        if m:
            s = replace(s, key=m.group(1))
        frag = re.search(r'"[^"\n]*"', fixed[start - (0 if kind == "quote" else 0):] if kind == "single"
                         else fixed[fixed.rfind('"', 0, start):])
        s = replace(s, fragment=frag.group(0) if frag else "")
    if kind == "colon":
        key = blines[line - 1].lstrip(" -").split(":", 1)[0]
        s = replace(s, key=key, before=key + ":", fragment=fixed_line.strip().lstrip("- "))
    if kind == "indent":
        key = blines[line - 1].lstrip(" -").split(":", 1)[0]
        s = replace(s, key=key, fragment=fixed_line)
    if kind in ("short_row", "unclosed"):
        s = replace(s, fragment=fixed_line)
    if kind in ("unquoted", "open_quote"):
        head = next(csv.reader([flines[0]]))
        cells = next(csv.reader([fixed_line]))
        at = next(n for n, c in enumerate(cells) if "," in c)
        s = replace(s, key=head[at], fragment=f'"{cells[at]}"')
    if kind == "rule_row":
        s = replace(s, fragment=flines[1], fixed_line=flines[1])
    if kind == "bracket":
        s = replace(s, edge="end", fixed_line=flines[-1])
    if fmt == "json":
        try:
            json.loads(broken)
        except json.JSONDecodeError as e:
            s = replace(s, message=str(e), pline=e.lineno, pcol=e.colno)
    if kind == "indent" and fmt == "yaml":
        s = replace(s, pline=line, pcol=col)
    s = replace(s, row=row_of(fmt, blines, line))
    if kind == "short_row":
        data_rows = len(blines) - (2 if fmt == "md_table" else 1 if fmt != "html_table" else 3)
        if s.row == data_rows - 1:
            s = replace(s, edge="last")
        s = replace(s, slots={"values": len(cells_of(fmt, blines[line - 1], blines[0])), "columns": len(names)})
    if kind == "unclosed":
        s = replace(s, slots={"tag": "td" if fmt == "html_table" else "li"})
    return s


def separator(fmt: str, header: str) -> str:
    """CSV's separator, by its header, which holds no comma of a value."""
    return "\t" if fmt == "tsv" else ";" if ";" in header else ","


def cells_of(fmt: str, line: str, header: str = "") -> list[str]:
    if fmt in ("csv", "tsv"):
        return next(csv.reader([line], delimiter=separator(fmt, header or line)))
    if fmt == "md_table":
        return line.strip("|").split("|")
    return re.findall(r"<td>", line)


def row_of(fmt: str, lines: list[str], line: int) -> int:
    """The record a line is in, from 0; -1 for a line of no record."""
    head = lines[:line]
    if fmt == "json":
        text = "\n".join(head)
        n = text.count("{") - 1
        return n if lines[0].startswith("[") and n >= 0 else -1
    if fmt == "yaml":
        return sum(x.startswith("- ") for x in head) - 1 if lines[0].startswith("- ") else -1
    if fmt == "kv":
        return sum(x == "---" for x in head)
    if fmt in ("csv", "tsv"):
        return line - 2
    if fmt in ("md_table", "html_table"):
        return line - 3 if fmt == "md_table" else line - 3
    if fmt == "md_list":
        return sum(x[:2] in ("- ", "* ") for x in head) - 1
    if fmt == "html_list":
        return line - 2
    return -1


# --- drawing --------------------------------------------------------------------

def _draw(i: int, seed: int | None = None) -> Repair | None:
    """The `i`th draw: the release's, or, with a `seed`, a fresh one
    for training, which shows no hold-out (`structured.fresh`)."""
    where = f"structured:repair:{i}" if seed is None else f"structured:repair:s{seed}:{i}"
    rng = random.Random(where)
    held = "" if seed is not None or i % HELD_EVERY != HELD_EVERY - 1 else GROUPS[(i // HELD_EVERY) % len(GROUPS)]
    # valid data and each mistake in each of its formats come in turn
    valid = i % 2 == 0
    fmt, mistake = (list(MISTAKES)[i // 2 % len(MISTAKES)], "") if valid else BROKEN[i // 2 % len(BROKEN)]
    if held == "cell":
        cell = [k for k, f in world.HELD["cells"] if f == fmt and k in MISTAKES.get(fmt, ())]
        if not cell:
            return None
        mistake = cell[0]
    elif (mistake, fmt) in CELLS:
        return None
    schemas = [s for s in SCHEMAS.values() if s.held == (held == "schema")]
    if mistake in ("unquoted", "open_quote"):
        schemas = [s for s in schemas if any(c.kind == "pair" for c in s.columns)]
        if not schemas:
            return None
    if mistake == "short_row":
        schemas = [s for s in schemas if TEXT_KEY in [c.id for c in s.columns]]
        if not schemas:
            return None
    schema = rng.choice(schemas)
    lo, hi = world.PROBE_ROWS if held == "size" else (1, 4)
    rows = min(rng.randint(lo, hi), schema.most_rows)
    if held == "size" and rows < lo:
        return None
    if mistake in ("short_row", "unclosed") or fmt in ("csv", "tsv", "md_table", "html_table"):
        rows = max(rows, 2)
    columns = world.PROBE_COLUMNS if held == "size" else rng.randint(2, 4)
    table = world.draw(rng, schema.id, rows, columns + (mistake == "short_row"), held == "names")
    for _ in range(20 if mistake in ("unquoted", "open_quote") else 0):
        if table.commas:
            break                   # these mistakes need a value with a comma
        table = world.draw(rng, schema.id, rows, columns, held == "names")
    if table.shape not in FORMATS[fmt].holds or mistake == "short_row" and TEXT_KEY not in table.columns[1:]:
        return None
    style = rng.choice(FORMATS[fmt].styles)
    if mistake in ("unquoted", "open_quote"):
        style = "comma"             # a semicolon's CSV needs no quotes for a comma
        if not table.commas:
            return None
    if fmt == "md_list":
        style = rng.choice(("dash_nested", "star_nested"))
    # broken data is asked whether it is valid in every plan but a parser's
    # message, so «is it valid?» is yes about as often as no (nsm.guess)
    # each mistake takes its ways in turn, so every way comes; a caret or a
    # diff is a block, a parser's message its own question, and the rest
    # answer «is it valid?» or «what is wrong?» after a bare «no»
    fits = [w for w, mistakes in WAYS.items() if mistake in mistakes]
    way = "" if valid else fits[i // (2 * len(BROKEN)) % len(fits)]
    plan = "valid" if valid else "block" if way in BLOCK_WAYS else "python" if way == "tool" \
        else rng.choice(("no", "bare"))
    english = fmt in ("csv", "tsv") and rng.random() < world.DATA["english_headers"]
    return Repair(table, fmt, style, english, rng.randrange(-4, 8), rng.randrange(3), rng.random() < 0.3,
                  mistake, rng.randrange(1 << 16), plan, way, rng.random() < 0.5, rng.randrange(1 << 16),
                  where, held)


def made() -> list[Repair]:
    """Valid and broken records, as many of each; a broken one that tells
    in every language, so the release holds them half and half."""
    from nsm.core.realize import Language
    langs = [Language.load(c) for c in ("uk", "en")]
    out, i, counts = [], 0, {True: 0, False: 0}
    while len(out) < RECORDS:
        r = _draw(i)
        i += 1
        if r is None or counts[not r.mistake] >= RECORDS // 2:
            continue
        if r.mistake and not all(render(lang, r) for lang in langs):
            continue
        counts[not r.mistake] += 1
        out.append(r)
    return out


# --- the words ------------------------------------------------------------------

def unit(fmt: str) -> str:
    return {"json": "object", "yaml": "record", "kv": "record", "md_list": "item",
            "html_list": "item"}.get(fmt, "table")


def answers(lang, way: str, s: Slip, fmt: str, key_forms: dict) -> list[str]:
    """Every wording of where the mistake is and what it is, as one line
    (or, for a caret, the line under the quoted one)."""
    w = lang.structured["repair"]
    cause = w["causes"][s.kind]
    if s.kind == "short_row":
        cause = cause.replace("{values}", w["values"][s.slots["values"]]).replace(
            "{columns}", w["columns"][s.slots["columns"]])
    cause = cause.replace("{tag}", s.slots.get("tag", ""))
    frames = w["ways"][way]
    if isinstance(frames, dict):
        frames = frames.get(unit(fmt) if way in ("row", "place") else
                            ("table" if unit(fmt) == "table" and "table" in frames else "object")
                            if way == "field" else s.edge, [])
    if isinstance(frames, str):
        frames = [frames]
    gen = key_forms.get("gen")
    nom = key_forms.get("nom")
    nth = w["nth"][s.row] if 0 <= s.row < len(w["nth"]) else None
    row = gen if any("{row:gen}" in f for f in frames) else nom
    needs = {"after": s.before, "between": s.value and s.after, "row": row, "place": nth,
             "field": s.key and row, "line_col": s.pline, "tool": s.message, "edges": s.edge,
             "fragment": s.fragment, "quoted": s.broken_line.strip()}
    if way in needs and not needs[way] or way == "row" and fmt == "html_list":
        return []
    out = []
    for frame in frames:
        text = frame
        if way == "tool":
            inner = answers(lang, "after" if s.before else "line", s, fmt, key_forms)
            if not inner:
                return []
            text = text.replace("{inner}", inner[0][:1].lower() + inner[0][1:])
        for k, v in {"{cause}": cause, "{before}": s.before, "{value}": s.value, "{after}": s.after,
                     "{line}": str(s.line), "{pline}": str(s.pline), "{pcol}": str(s.pcol),
                     "{row:gen}": gen or "", "{row}": nom or "", "{nth}": nth or "", "{key}": s.key, "{message}": s.message,
                     "{broken_line}": s.broken_line.strip(), "{fragment}": s.fragment}.items():
            text = text.replace(k, v)
        out.append(text)
    return out


def sentence(lang, text: str) -> str:
    """An answer as written: a capital, the euphony, a full stop."""
    text = R.say(lang, text)
    return text if text.endswith((".", "?", "!", "`")) else text + "."


@dataclass(frozen=True, slots=True)
class Asked:
    """Whether the data is valid, as one wording asks it, and the answers
    that fit it: a yes or a no to a question, a statement to a request
    («Перевір цей JSON.» → «Усе правильно.», never «Так.»)."""
    text: str
    yes: tuple[str, ...]
    no: str                   # the frame of a no that says where: {answer}
    no_bare: str


def asks(lang, fmt: str) -> list[Asked]:
    """Every wording of «is it valid?» of data in `fmt`: {this} the data
    as an object («цей JSON», "these records"), {in_this} the place of
    a mistake in it («у цьому JSON», "in these records")."""
    rep = lang.structured["repair"]
    this, in_this = lang.structured["convert"]["this"][fmt], rep["in_this"][fmt]
    said = lambda v: R.say(lang, v.replace("{this}", this).replace("{in_this}", in_this))
    return [Asked(said(v), tuple(rep["yes"]), rep["no"], rep["no_bare"]) for v in rep["valid"]] + \
        [Asked(said(v), tuple(rep["clean"]), rep["found"], rep["found_bare"]) for v in rep["check"]]


def lowered(text: str) -> str:
    return text[:1].lower() + text[1:]


def caret_block(lang, s: Slip) -> list[str]:
    """The broken line, and under it a caret at the place with the cause."""
    cause = lang.structured["repair"]["causes"][s.kind].replace("{tag}", s.slots.get("tag", ""))
    return ["< ```", s.broken_line, " " * (s.col - 1) + "^ " + cause, "```"]


def diff_block(s: Slip) -> list[str]:
    lines = ["< ```diff"]
    if s.broken_line:
        lines.append("-" + s.broken_line)
    lines += ["+" + s.fixed_line, "```"]
    return lines


def render(lang, r: Repair) -> str | None:
    """The record in the language; None where its words cannot tell it,
    the mistake has no place in this text, or it goes over the cap."""
    w = lang.structured
    told = world.told(lang, r.table)
    if told is None:
        return None
    f = FORMATS[r.fmt]
    names = list(told.keys) if f.data and r.fmt not in ("csv", "tsv") or r.english else list(told.headers)
    view = Told(told.keys, tuple(names), told.rows, told.yes, told.no)
    title = R.pick(w["schemas"][r.table.schema]["title"], r.draw)
    valid = write.write(r.fmt, r.style, view, names, title)
    rep = w["repair"]
    pick = lambda options, salt=0: options[(r.wording + salt) % len(options)]
    valid_q = pick(asks(lang, r.fmt))
    facts = ""
    if not r.mistake:
        broken = valid
    elif r.mistake == "short_row":
        row = r.at % len(r.table.rows)
        broken = short_row(r.table, told, r.fmt, valid, names, row)
        if broken is None:
            return None
        c = r.table.columns.index(TEXT_KEY)
        frame = w["transform"]["facts"][TEXT_KEY]
        city = told.rows[row][c].forms.get("in")
        if city is None:
            return None
        facts = R.say(lang, frame.replace("{row}", told.rows[row][0].data).replace("{value:in}", city))
    else:
        found = places(r.mistake, r.fmt, r.style, valid)
        if not found:
            return None
        broken = found[r.at % len(found)][1]
    body = broken
    data = R.presented(lang, r.table.schema, r.fmt, r.style, r.lead, r.fence, r.draw, names, body)
    if facts:
        data = [facts, *data]
    turns: list[str] = []
    if not r.mistake:
        turns = ["> " + valid_q.text, "< " + pick(valid_q.yes, 1)]
    else:
        s = slip(r.mistake, r.fmt, broken, valid, names)
        key = told.rows[s.row][0] if 0 <= s.row < len(told.rows) else None
        said = answers(lang, r.way, s, r.fmt, key.forms if key else {}) if r.way not in BLOCK_WAYS else []
        if r.way not in BLOCK_WAYS and not said:
            return None
        answer = sentence(lang, pick(said)) if said else ""
        if r.plan == "no":
            turns += ["> " + valid_q.text, "< " + valid_q.no.replace("{answer}", lowered(answer))]
        elif r.plan == "bare":
            turns += ["> " + valid_q.text, "< " + valid_q.no_bare,
                      "> " + R.say(lang, pick(rep["wrong"])), "< " + answer]
        elif r.plan == "python":
            if not s.message:
                return None
            turns += ["> " + R.say(lang, pick(rep["python"]).replace("{message}", s.message)), "< " + answer]
        elif r.plan == "block":
            turns += ["> " + valid_q.text, "< " + valid_q.no_bare,
                      "> " + R.say(lang, pick(rep["wrong"]))]
            turns += caret_block(lang, s) if r.way == "caret" else diff_block(s)
        else:
            turns += ["> " + R.say(lang, pick(rep["wrong"])), "< " + answer]
        ask = rep["fill"] if r.mistake == "short_row" else rep["fix"]
        turns += ["> " + R.say(lang, pick(ask, 2)), f"< ```{f.fence if r.tagged else ''}",
                  *valid.split("\n"), "```"]
    lines = [turns[0], *data, *turns[1:]] if r.before else [*data, *turns]
    text = "\n".join(lines)
    return text if world.fits(text) else None
