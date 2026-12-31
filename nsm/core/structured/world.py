"""The world of a structured record: a small table, drawn from a schema
of schemas.yaml, and the same table told in a language.

A table is drawn once, with values that name no word (`draw`): a person
is a gender and a number, a city or a thing its identifier, a number a
number. Each language then tells it (`told`) with its own words: the
first names of its lists, the cities of the geography records, the
things of objects.yaml, the words of its structured.yaml. So a
conversion's input and answer are two writings of one world, and every
answer is computed from the rows, never from a text.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from nsm.core import names, yamlio

DATA = yamlio.loads(Path(__file__).with_name("schemas.yaml").read_text(encoding="utf-8"))[0]
CAP: int = DATA["cap"]
CAP_DENSE: int = DATA["cap_dense"]
ROWS: tuple[int, int] = tuple(DATA["rows"])
COLUMNS: tuple[int, int] = tuple(DATA["columns"])
PROBE_ROWS: tuple[int, int] = tuple(DATA["probe_rows"])
PROBE_COLUMNS: int = DATA["probe_columns"]
HELD = DATA["held"]
NAMES = 10_000            # a person is a number below this, read modulo the language's list
DAYS = 7
WORDS = 8                 # the names a column of words has (a choir's) in every language


def fits(text: str) -> bool:
    """Whether a record is short enough: 640 characters, fewer with HTML."""
    return len(text) <= (CAP_DENSE if "</t" in text or "</li>" in text else CAP)


@dataclass(frozen=True, slots=True)
class Column:
    id: str                       # the English identifier: a JSON or YAML key
    kind: str                     # where its values come from (schemas.yaml)
    of: tuple[str, ...] = ()      # the identifiers it draws from
    lo: int = 0
    hi: int = 0
    agrees: str = ""              # the column whose gender its words take
    gender: str = ""              # a person's gender, where the column fixes it
    zero: tuple[str, ...] = ()    # a yes-no that is yes when these columns are 0
    words: str = ""               # the part of `values` its words are in, if not its own
    adds: bool = True             # a number people add up: not a year or an hour
    says: str = ""                # the card its name says, where the identifier is none
    apart: str = ""               # a column of the row its value never equals: a trip goes elsewhere


@dataclass(frozen=True, slots=True)
class Schema:
    id: str
    key: str
    columns: tuple[Column, ...]
    held: bool

    @property
    def agreeing(self) -> frozenset[str]:
        """The columns whose words agree with their row («синя чашка»)."""
        return frozenset(c.id for c in self.columns if c.agrees)

    def column(self, cid: str) -> Column:
        return next(c for c in self.columns if c.id == cid)

    @property
    def most_rows(self) -> int:
        """The rows a table of it can have: no two share the key."""
        key = self.column(self.key)
        return {"day": DAYS, "object": len(key.of), "word": len(key.of) or 8,
                "pet": 12, "city": 50}.get(key.kind, 99)


@dataclass(frozen=True, slots=True)
class Format:
    id: str
    ext: str
    fence: str
    holds: tuple[str, ...]        # rows, one, lists
    styles: tuple[str, ...]
    data: bool                    # a yes-no as true or false


def _column(c: dict) -> Column:
    return Column(c["column"], c["kind"], tuple(c.get("of", ())), c.get("from", 0), c.get("to", 0),
                  c.get("agrees", ""), c.get("gender", ""), tuple(c.get("zero", ())), c.get("words", ""),
                  c.get("sum", True), c.get("says", ""), c.get("apart", ""))


SCHEMAS: dict[str, Schema] = {
    s["schema"]: Schema(s["schema"], s["key"], tuple(map(_column, s["columns"])),
                        s["schema"] in HELD["schemas"])
    for s in DATA["schemas"]}
FORMATS: dict[str, Format] = {
    f["format"]: Format(f["format"], f["ext"], f["fence"], tuple(f["holds"]), tuple(f["styles"]),
                        bool(f.get("data")))
    for f in DATA["formats"]}


@dataclass(frozen=True, slots=True)
class Table:
    """Rows of language-neutral values: a person ("f", 4021), a city
    "kyiv", a number 34, a yes-no True, a list of people a tuple."""
    schema: str
    columns: tuple[str, ...]      # the key first, then the schema's order
    rows: tuple[tuple, ...]
    held_names: bool = False      # its people come from the held-out names

    @property
    def kinds(self) -> tuple[str, ...]:
        s = SCHEMAS[self.schema]
        return tuple(s.column(c).kind for c in self.columns)

    @property
    def commas(self) -> bool:
        """Whether a value holds a comma («українська, польська»): a list's
        line that names no column could not be cut into its cells."""
        return "pair" in self.kinds

    @property
    def shape(self) -> str:
        """lists, where a value is a list; one, for a single row; rows."""
        if "people" in self.kinds:
            return "lists"
        return "one" if len(self.rows) == 1 else "rows"


def _value(rng: random.Random, col: Column, palette: list) -> object:
    if palette:
        return rng.choice(palette)
    if col.kind == "person":
        return (col.gender or rng.choice("mf"), rng.randrange(NAMES))
    if col.kind == "people":
        return tuple((rng.choice("mf"), rng.randrange(NAMES)) for _ in range(rng.randint(2, 3)))
    if col.kind in ("number",):
        return rng.randint(col.lo, col.hi)
    if col.kind == "yesno":
        return rng.random() < 0.5
    if col.kind == "day":
        return rng.randrange(DAYS)
    if col.kind == "word" and not col.of:
        return rng.randrange(NAMES)
    return rng.choice(_ids(col))


@cache
def _ids(col: Column) -> tuple[str, ...]:
    if col.of:
        return col.of
    return {"city": _cities(), "pet": _pets(), "shop": _shops()}[col.kind]


@cache
def _cities() -> tuple[str, ...]:
    from nsm.core import geography
    return tuple(sorted(geography.COORDS))


def _pets() -> tuple[str, ...]:
    return tuple(o for o in _objects() if o.startswith("name_"))


def _shops() -> tuple[str, ...]:
    return tuple(o for o in _objects() if o.startswith("org_"))


@cache
def _objects() -> tuple[str, ...]:
    path = Path(__file__).parents[1] / "objects.yaml"
    return tuple(o["object"] for o in yamlio.loads(path.read_text(encoding="utf-8")))


def _palette(rng: random.Random, col: Column, rows: int) -> list:
    """A few values a column's rows share, so that a count or a filter
    finds more than one: three cities for six people."""
    if col.kind == "pair":
        return [tuple(rng.sample(col.of, 2)) for _ in range(max(2, (rows + 1) // 2))]
    if col.kind == "city" or col.of:
        ids = list(_ids(col))
        return rng.sample(ids, min(len(ids), max(2, (rows + 1) // 2)))
    if col.kind == "person" and not col.gender:
        return [("mf"[i % 2], rng.randrange(NAMES)) for i in range(max(2, rows // 2))]
    return []


def draw(rng: random.Random, schema: str, rows: int, columns: int,
         held_names: bool = False) -> Table:
    """A table of `rows` rows and `columns` columns, the key among them:
    keys apart, a number column's values apart where its range allows
    (a most or a least is then one row), a yes-no that says a shelf is
    empty when its counts are 0."""
    s = SCHEMAS[schema]
    others = [c for c in s.columns if c.id != s.key]
    chosen = set(rng.sample([c.id for c in others], min(len(others), columns - 1)))
    cols = [s.column(s.key)] + [c for c in others if c.id in chosen]
    key = cols[0]
    keys = _keys(rng, key, rows)
    palettes = {c.id: _palette(rng, c, rows) for c in cols[1:]}
    numbers = {c.id: rng.sample(range(c.lo, c.hi + 1), rows) for c in cols[1:]
               if c.kind == "number" and c.hi - c.lo + 1 >= rows}
    out = []
    for i in range(rows):
        row = {key.id: keys[i]}
        for c in cols[1:]:
            palette = palettes[c.id]
            if c.apart in row:
                palette = [v for v in palette if v != row[c.apart]] or \
                    [v for v in _ids(c) if v != row[c.apart]]
            row[c.id] = numbers[c.id][i] if c.id in numbers else _value(rng, c, palette)
        for c in cols:
            counts = [z for z in c.zero if z in row]
            if counts and row[c.id]:
                row.update(dict.fromkeys(counts, 0))
            elif counts and all(row[z] == 0 for z in counts):
                row[c.id] = True
        out.append(tuple(row[c.id] for c in cols))
    return Table(schema, tuple(c.id for c in cols), tuple(out), held_names)


def _keys(rng: random.Random, col: Column, rows: int) -> list:
    if col.kind == "index":
        return list(range(1, rows + 1))
    if col.kind == "day":
        return sorted(rng.sample(range(DAYS), rows))
    if col.kind == "person":
        return [(rng.choice("mf"), n) for n in rng.sample(range(NAMES), rows)]
    if col.kind == "word" and not col.of:
        return rng.sample(range(WORDS), rows)
    return rng.sample(list(_ids(col)), rows)


# --- the table in a language ---------------------------------------------------

@dataclass(frozen=True, slots=True)
class Cell:
    """A value as a language writes it: `data` for JSON, YAML, CSV and
    TSV (a str, an int, a bool, a list of str), `forms` the word's
    forms where it has them («Марта», «Марті»), `gender` its gender."""
    data: object
    forms: dict
    gender: str = ""


@dataclass(frozen=True, slots=True)
class Told:
    keys: tuple[str, ...]         # English identifiers
    headers: tuple[str, ...]      # the language's names of the columns
    rows: tuple[tuple[Cell, ...], ...]
    yes: str
    no: str

    def human(self, cell: Cell) -> str:
        """The cell as a human format writes it: «так», «Оля, Тарас»."""
        v = cell.data
        if isinstance(v, bool):
            return self.yes if v else self.no
        if isinstance(v, list):
            return ", ".join(v)
        return str(v)


def told(lang, table: Table) -> Told | None:
    """The table in the language, or None where two of its people would
    share a form, or its words lack one."""
    w = lang.structured
    s = SCHEMAS[table.schema]
    pool = names.pools(lang)[1 if table.held_names else 0].first
    cast: dict[tuple, dict] = {}
    taken: set[str] = set()

    def person(p: tuple) -> dict | None:
        if p not in cast:
            choices = pool[p[0]]
            for step in range(len(choices)):
                entry = choices[(p[1] + step) % len(choices)]
                forms = {"nom": entry["name"], **{k: v for k, v in entry.items()
                                                 if k in names.CASES and k != "name"}}
                if taken.isdisjoint(f.lower() for f in forms.values()):
                    taken.update(f.lower() for f in forms.values())
                    cast[p] = forms
                    break
            else:
                return None
        return cast[p]

    rows = []
    for row in table.rows:
        cells: dict[str, Cell] = {}
        for cid, v in zip(table.columns, row):
            col = s.column(cid)
            cell = _cell(lang, w, col, v, cells, person)
            if cell is None:
                return None
            cells[cid] = cell
        rows.append(tuple(cells[c] for c in table.columns))
    headers = tuple(header(w, table.schema, c) for c in table.columns)
    return Told(table.columns, headers, tuple(rows), w["values"]["yes"], w["values"]["no"])


def header(w: dict, schema: str, column: str) -> str:
    """A column's name in the human formats: the schema's own («Кличка»
    of a pet), else the language's («Ім'я»)."""
    return w["schemas"][schema].get("columns", {}).get(column) or w["columns"][column]


def _cell(lang, w: dict, col: Column, v, cells: dict, person) -> Cell | None:
    k = col.kind
    if k == "person":
        forms = person(v)
        return forms and Cell(forms["nom"], forms, v[0])
    if k == "people":
        found = [person(p) for p in v]
        return None if None in found else Cell([f["nom"] for f in found], {})
    if k in ("number", "index", "yesno"):
        return Cell(v, {})
    if k == "city":
        forms = lang.geography["cities"][v]
        return Cell(forms["nom"], forms)
    if k == "object":
        forms = lang.objects[v]
        return Cell(forms["nom"], forms, forms.get("gender", ""))
    if k == "pet":
        forms = lang.pet_names[v]
        return Cell(forms["nom"], forms)
    if k == "shop":
        forms = lang.org_names[v]
        return Cell(forms["nom"], forms)
    if k == "day":
        days = lang.calendar["days"]
        return Cell(days["nom"][v], {case: days[case][v] for case in days})
    if k == "pair":                          # two words in one value: «українська, польська»
        words = w["values"][col.words]
        text = ", ".join(words[x] for x in v)
        return Cell(text, {"nom": text})
    if k == "skill":
        return Cell(lang.skills[v]["inf"], {})
    words = w["values"][col.words or (col.id if col.kind == "word" else col.kind)]
    word = words[v % len(words)] if isinstance(v, int) else words.get(v)
    if isinstance(word, dict):               # by the gender of the column it agrees with
        word = word.get(cells[col.agrees].gender if col.agrees in cells else "m") or word.get("m")
    return Cell(word, {"nom": word}) if word else None
