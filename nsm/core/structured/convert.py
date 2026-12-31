"""The `convert` records: a table in one format, a request to write it in
another, and the answer, the same rows in the target format as a fenced
block (§3.3).

    name;animal;age
    Мурко;кіт;3
    Бровко;собака;7
    > Перетвори цей CSV на JSON: з відступом у два пробіли.
    < ```json
    [
      {
        "name": "Мурко",
        ...

A conversion keeps every name as it is, so its columns are the English
identifiers in every format, tables included (D5); values are written
verbatim, a yes-no as `true` in JSON, YAML, CSV and TSV and in the
language's words elsewhere. A pair is drawn only between two formats
that both hold the table's shape; the held pairs of §7 only for probe.
The target is written in its default style (the first of schemas.yaml)
unless the request names another. A list whose lines name no column
comes without names, and the request gives them.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from nsm.core.structured import read as R
from nsm.core.structured import world, write
from nsm.core.structured.world import FORMATS, SCHEMAS, Table, Told

RECORDS = 800             # convert records a language (§8)
HELD_EVERY = 10
GROUPS = ("schema", "pair", "size", "names")
PAIRS = {tuple(p) for p in world.HELD["pairs"]}
# the styles a request may name, beside the target's default
NAMED_STYLES = {"json": ("pretty", "one_line"), "csv": ("semicolon",), "md_list": ("star",),
                "md_numbered": ("paren",), "html_list": ("ol",), "md_table": ("aligned",),
                "fixed": ("right",)}


@dataclass(frozen=True, slots=True)
class Convert:
    table: Table
    source: str
    style: str
    target: str
    target_style: str
    named: bool                 # the request names the target's style
    lead: int
    fence: int
    before: bool
    tagged: bool
    wording: int
    draw: str
    held: str = ""

    @property
    def fmt(self) -> str:
        """The input's format, as every family names it."""
        return self.source

    @property
    def tags(self) -> frozenset[str]:
        tags = {"structured:convert", "kind:convert", f"from:{self.source}", f"to:{self.target}",
                f"schema:{self.table.schema}"}
        if self.held:
            tags |= {"structured:held", f"held:{self.held}"}
        return frozenset(tags)


def pairs(shape: str) -> list[tuple[str, str]]:
    """Every ordered pair of formats that both hold the shape."""
    return [(a, b) for a in FORMATS for b in FORMATS
            if a != b and shape in FORMATS[a].holds and shape in FORMATS[b].holds]


def _draw(i: int, seed: int | None = None) -> Convert | None:
    """The `i`th draw: the release's, or, with a `seed`, a fresh one
    for training, which shows no hold-out (`structured.fresh`)."""
    where = f"structured:convert:{i}" if seed is None else f"structured:convert:s{seed}:{i}"
    rng = random.Random(where)
    held = "" if seed is not None or i % HELD_EVERY != HELD_EVERY - 1 else GROUPS[(i // HELD_EVERY) % len(GROUPS)]
    if i % 13 == 12 and held in ("", "names"):    # the 13th source: the rows told as text (§2.3)
        from nsm.core.structured import text
        table = text.draw(rng, rng.randint(2, 4), held == "names")
        if table is None:
            return None
        target = rng.choice([f for f in FORMATS if "rows" in FORMATS[f].holds])
        return Convert(table, "text", "", target, FORMATS[target].styles[0], False, -1, 0,
                       rng.random() < 0.3, rng.random() < 0.5, rng.randrange(1 << 16),
                       where, held)
    schemas = [s for s in SCHEMAS.values() if s.held == (held == "schema")]
    schema = rng.choice(schemas)
    lo, hi = world.PROBE_ROWS if held == "size" else (1, 4)
    rows = min(rng.randint(lo, hi), schema.most_rows)
    if held == "size" and rows < lo:
        return None
    columns = world.PROBE_COLUMNS if held == "size" else rng.randint(2, 4)
    table = world.draw(rng, schema.id, rows, columns, held == "names")
    found = [p for p in pairs(table.shape) if (p in PAIRS) == (held == "pair")]
    if not found:
        return None
    source, target = found[i % len(found)] if held != "pair" else rng.choice(found)
    if table.commas and {source, target} & R.LIST_LIKE:
        return None                 # a list's line could not be cut into its cells
    if source == "kv" and rows == 1:
        return None                 # one `key: value` record with English keys is YAML
    style = rng.choice(FORMATS[source].styles)
    # a request that names the columns names no style as well
    named = target in NAMED_STYLES and rng.random() < 0.4 and not (
        unnamed(source, style) and not nameless(target, FORMATS[target].styles[0]))
    target_style = rng.choice(NAMED_STYLES[target]) if named else FORMATS[target].styles[0]
    return Convert(table, source, style, target, target_style, named, rng.randrange(-4, 8),
                   rng.randrange(3), rng.random() < 0.3, rng.random() < 0.5, rng.randrange(1 << 16),
                   where, held)


def made() -> list[Convert]:
    out, i = [], 0
    while len(out) < RECORDS:
        r = _draw(i)
        if r is not None:
            out.append(r)
        i += 1
    return out


def nameless(fmt: str, style: str) -> bool:
    """A list whose lines name no column."""
    return (fmt, style) in write.NAMELESS


def unnamed(fmt: str, style: str) -> bool:
    """A source that does not name all its columns: a list whose lines
    name none, or headings and a nested list, whose key is the row's own
    line. Its request names them."""
    return fmt == "text" or nameless(fmt, style) or fmt == "md_headings" or \
        fmt == "md_list" and style.endswith("nested")


def requests(lang, source: str, style: str, target: str, target_style: str, named: bool,
             names: list[str]) -> list[str]:
    """Every wording of the request: the target named, its style where
    the request names one, the columns where the source has no names
    and the target has."""
    w = lang.structured
    c = w["convert"]
    fmt = w["formats"][target]
    this = c["this"][source]
    columns = R.joined(lang, [w["transform"]["quote"].format(n) for n in names]) if names else ""
    if unnamed(source, style) and not nameless(target, target_style):
        frames = c["with_columns"]
    elif named:
        frames = c["with_style"]
    else:
        frames = c["plain"]
    out = []
    for frame in frames:
        for word in fmt:
            text = frame.replace("{format}", word).replace("{source}", this).replace("{columns}", columns)
            if named:
                text = text.replace("{style}", c["styles"][target][target_style])
            out.append(R.say(lang, text))
    return out


def render(lang, r: Convert) -> str | None:
    told = world.told(lang, r.table)
    if told is None:
        return None
    w = lang.structured
    names = list(told.keys)
    view = Told(told.keys, told.keys, told.rows, told.yes, told.no)
    title = R.pick(w["schemas"][r.table.schema]["title"], r.draw)
    if r.source == "text":
        from nsm.core.structured import text
        said = text.sentences(lang, r.table, told)
        if not said:
            return None
        data = [said]
    elif nameless(r.source, r.style):
        body = write.write(r.source, r.style, view, names, title)
        if r.fence:
            body = f"```{FORMATS[r.source].fence if r.fence == 1 else ''}\n{body}\n```"
        data = [w["leads"]["any"][2].format(title=title), body]
    else:
        body = write.write(r.source, r.style, view, names, title)
        data = R.presented(lang, r.table.schema, r.source, r.style, r.lead, r.fence, r.draw, names, body)
    said = requests(lang, r.source, r.style, r.target, r.target_style, r.named, names)
    request = "> " + said[r.wording % len(said)]
    answer = write.write(r.target, r.target_style, view, names, title)
    block = [f"< ```{FORMATS[r.target].fence if r.tagged else ''}", *answer.split("\n"), "```"]
    lines = [request, *data, *block] if r.before else [*data, request, *block]
    text = "\n".join(lines)
    return text if world.fits(text) else None
