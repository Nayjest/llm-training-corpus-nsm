"""People's names: the slots a record is written with, and the real
names it is told with.

A record draws its people as slots: the first PEOPLE of names.yaml, by
index, a man's at an even one and a woman's at an odd one, so a record
that draws an index knows the gender. `nsm.audit` checks that they
alternate and that each has every form a record type takes.

The text is written with a marker in each place a name goes (`marked`):
the person's slot and the case the sentence asks for. `rename` then
gives every slot of the record a person of its gender — a first name
from first_names.yaml and, by the style it draws from the grammar's
`naming`, a surname and a title — and writes each marker as that
person's form in that case: «Іванові Ткаченку», then «Іванові». So the
names are as many as the language lists, each record has its own, and
no record type changes to get them.

The checks read the same records with the slots' own names (`plain`),
as they always did, and `test_names` holds that the text they read and
the text told of real people differ in the names alone. One name in
HELD_EVERY, with every name and surname that shares a form with it, is
held out: train never meets it, and `probe` tells stories of it.
"""

from __future__ import annotations

import functools
import random
import re
import unicodedata
import zlib
from array import array
from bisect import bisect_right
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nsm.core.realize import Language

PEOPLE = 50               # names a record draws from (names.yaml, by index)
HELD_EVERY = 20           # one name and one surname in this many is held out
CAST = 10                 # the most people a story names: what the held-out names must fill
CASES = ("name", "gen", "genp", "dat", "obj", "objp", "ins", "voc")
# A marker is a word no text has: Glagolitic letters, a capital, the slot
# in two letters, «ⱞ» and the case. The realizer takes it for a name: it
# starts with a capital, and every case of one person begins with the
# same four letters, so it is one word to the rule against repeating one
# (realize.STEM)
MARK = "\u2c00"
MARKER = re.compile("[\u2c00\u2c30]([\u2c30-\u2c33])([\u2c30-\u2c3f])\u2c5e([\u2c40-\u2c47])")
# where a sentence starts, so a name with a title is written «Пан Ткаченко»
STARTS = re.compile(r"(?:^|[.!?…][»”\"]? |^[<>] |^— |[«„“])$")
TRIES = 50                # draws of a name that shares no form with the others
RING = 64                 # points of a name on its list's ring: each name's share within about 1/8 of the others'
# record types whose text says how its people are related («Оля — донька
# Тараса»): none of them is given a surname, or a daughter would have
# another than her father
KIN = {"relation": "family"}


def gender(i: int) -> str:
    """m for a man's name, f for a woman's: by the index."""
    return "m" if i % 2 == 0 else "f"


def person(lang: Language, i: int) -> dict:
    """A name in its forms: `nom` and the cases names.yaml gives."""
    entry = lang.names[i % len(lang.names)]
    return {"nom": entry["name"], **{k: v for k, v in entry.items() if k not in ("name", "gender")}}


# --- the markers -------------------------------------------------------------

def _mark(slot: int, case: str) -> str:
    return (MARK + chr(0x2C30 + slot // 16) + chr(0x2C30 + slot % 16) + "\u2c5e"
            + chr(0x2C40 + CASES.index(case)))


def _slot(m: re.Match) -> int:
    return (ord(m.group(1)) - 0x2C30) * 16 + ord(m.group(2)) - 0x2C30


def marked(lang: Language) -> Language:
    """The language whose names are markers: each slot in each case it
    has a form for, so the text says which person and which case. One
    per language, so what it works out once serves every record."""
    if id(lang) not in _MARKED:
        names = [{"name": _mark(i, "name"), "gender": n["gender"],
                  **{k: _mark(i, k) for k in n if k in CASES and k != "name"}}
                 for i, n in enumerate(lang.names)]
        _MARKED[id(lang)] = (lang, replace(lang, names=names, _memo={}))
    return _MARKED[id(lang)][1]


_MARKED: dict[int, tuple[Language, Language]] = {}      # id → the language, its marked one


def slots(text: str) -> list[int]:
    """The slots a marked text names, in the order it first names them."""
    found: dict[int, None] = {}
    for m in MARKER.finditer(text):
        found.setdefault(_slot(m))
    return list(found)


# --- who is who --------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Called:
    """A person of a record, in every case: as the text names them the
    first time, and every time after."""

    first: dict[str, str]
    later: dict[str, str]
    # what was drawn for them, for `told`'s marks: (part, its forms) of
    # the first name and of each surname, and the gender drawn by
    parts: tuple[tuple[str, dict], ...] = ()
    gender: str = ""


@dataclass(frozen=True, slots=True)
class Pool:
    """The names a record's people are drawn from."""

    first: dict[str, list[dict]]        # gender → first names
    rare: dict[str, list[dict]]         # gender → `rare` first names
    families: list[dict]                # {"m": forms, "f": forms}


def pools(lang: Language) -> tuple[Pool, Pool]:
    """The names train and valid draw from, and the held-out ones. A
    name is held out with every name and surname that shares a form
    with it — «Олександр» with «Олександра», whose nominative is his
    genitive — so a train record never shows a held-out form."""
    key = id(lang)
    if key not in _POOLS:
        _POOLS[key] = (lang, _split(lang))     # the language kept, so the id is its own
    return _POOLS[key][1]


_POOLS: dict[int, tuple[Language, tuple[Pool, Pool]]] = {}


def _split(lang: Language) -> tuple[Pool, Pool]:
    entries = [(g, n) for g in ("m", "f") for n in lang.first_names.get(g, ())]
    entries += [("family", f) for f in lang.surnames]
    parent = list(range(len(entries)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict[str, int] = {}
    for i, (_, entry) in enumerate(entries):
        for form in _forms_of(entry):
            j = owner.setdefault(form, i)
            parent[root(i)] = root(j)
    forced = {n["name"] for n in lang.held_names}
    # Keep whole homograph families together. Holding Will out also
    # removes the German exponent of WANT from definitions. Explicitly
    # held names always take precedence.
    common = {"de": {"will"}}.get(lang.code, set())
    reserved = {root(i) for i, (_, entry) in enumerate(entries)
                if any(form.lower() in common for form in _forms_of(entry))}
    held_roots = {root(i) for i, (_, entry) in enumerate(entries)
                  if _forms_of(entry) & forced
                  or root(i) not in reserved and zlib.crc32(_key(entry).encode()) % HELD_EVERY == 0}
    train, held = (Pool({"m": [], "f": []}, {"m": [], "f": []}, []) for _ in range(2))
    for i, (kind, entry) in enumerate(entries):
        pool = held if root(i) in held_roots else train
        if kind == "family":
            pool.families.append(entry)
        else:
            (pool.rare if entry.get("rare") else pool.first)[kind].append(entry)
    return train, held


def held_forms(lang: Language) -> set[str]:
    """Every form of the held-out names and surnames, and of names.yaml's
    `held_out` ones."""
    held = pools(lang)[1]
    entries = [*held.first["m"], *held.first["f"], *held.rare["m"], *held.rare["f"],
               *held.families, *lang.held_names]
    return set().union(*map(_forms_of, entries)) if entries else set()


def _key(entry: dict) -> str:
    return entry["m"]["name"] if "m" in entry else entry["name"]


def _forms_of(entry: dict) -> set[str]:
    """Every form of a name, or of both a family's surnames."""
    if "m" in entry:
        return _forms_of(entry["m"]) | _forms_of(entry["f"])
    return {v for k, v in entry.items() if k in CASES}


def cast(lang: Language, text: str, rng: random.Random, context: str = "") -> dict[int, Called]:
    """A person for each slot the marked text names: a first name of the
    slot's gender, and a style of the grammar's `naming` with what it
    needs. `context`: «family» — the record tells how its people are
    related, so none has a surname of their own; «child» — a child may
    be among them, so no style marked `adult` («пан Ткаченко»). Nor is it
    drawn for someone the text addresses («Іване!»): they are spoken to
    as a friend. No two people share a form."""
    train, held = pools(lang)
    pool = held if lang.held else train
    taken: set[str] = set()
    out = {}
    for slot in slots(text):
        g = lang.names[slot]["gender"]
        addressed = _mark(slot, "voc") in text
        style = _style(lang, pool, rng, context, addressed)
        rare = pool.rare[g] and rng.random() < float(lang.naming.get("rare", 0))
        parts: dict[str, dict] = {"first": draw((pool.rare if rare else pool.first)[g],
                                                 rng, taken)}
        for part in ("surname", "surname2"):
            if "{" + part + "}" in style["first"] + style["later"]:
                parts[part] = draw(pool.families, rng, taken)[g]
        if "{title}" in style["first"] + style["later"]:
            parts["title"] = rng.choice(lang.naming["titles"][g])
        out[slot] = Called(declined(lang, style["first"], parts),
                           declined(lang, style["later"], parts),
                           tuple((p, f) for p, f in parts.items() if p != "title"), g)
    return out


def _style(lang: Language, pool: Pool, rng: random.Random, context: str,
           addressed: bool) -> dict:
    styles = [s for s in lang.naming.get("styles", ())
              if (pool.families or "{surname" not in s["first"] + s["later"])
              and (lang.naming.get("titles") or "{title}" not in s["first"] + s["later"])
              and not (s.get("adult") and (context in ("child", "family") or addressed))
              and not (context == "family" and "{surname" in s["first"] + s["later"])]
    if not styles:
        return {"first": "{first}", "later": "{first}"}
    return rng.choices(styles, weights=[s.get("weight", 1) for s in styles])[0]


def draw(choices: list[dict], rng: random.Random, taken: set[str]) -> dict:
    """One of `choices` that shares no form with the record's other people."""
    for _ in range(TRIES):
        entry = _on_ring(choices, rng)
        forms = _forms_of(entry)
        if not forms & taken:
            taken |= forms
            return entry
    raise ValueError("no name left that shares no form with the others")


def _on_ring(choices: list[dict], rng: random.Random) -> dict:
    """One of `choices`, by where a random point falls on their ring: each
    name has RING points, placed by a hash of the name, and the point is
    the first after the drawn one. A name added to a list or taken out of
    it changes only the draws that fall next to its own points, about one
    in as many as the list has names; with `rng.choice` every draw past
    its place in the list would move to the next name."""
    points, owners = _ring(choices)
    i = bisect_right(points, rng.getrandbits(64))
    return choices[owners[i % len(owners)]]


def _ring(choices: list[dict]) -> tuple[array, array]:
    """The ring's points in order, and the place in `choices` of each
    point's name. A name's points are drawn from a seed of the name
    itself, which SHA-512 hashes, so they fall evenly and the same in
    every run."""
    key = id(choices)
    if key not in _RINGS:
        names = tuple(map(_key, choices))
        ring = _RING_NAMES.get(names)
        if ring is None:
            placed = []
            for i, name in enumerate(names):
                bits = random.Random(f"ring/{name}").getrandbits
                placed += [bits(64) << 24 | i for _ in range(RING)]
            placed.sort()
            mask = (1 << 24) - 1
            ring = (array("Q", [p >> 24 for p in placed]),
                    array("L", [p & mask for p in placed]))
            _RING_NAMES[names] = ring
        _RINGS[key] = (choices, ring)
    return _RINGS[key][1]     # the list kept, so the id is its own


_RINGS: dict[int, tuple[list, tuple[array, array]]] = {}
_RING_NAMES: dict[tuple[str, ...], tuple[array, array]] = {}


def declined(lang: Language, template: str, parts: dict[str, dict]) -> dict[str, str]:
    """`template` («{first} {surname}») in every case. Where the grammar
    gives `forms`, the phrase is said in the nominative and the case's
    pattern wraps it all: "John Smith's", «a don Juan»; otherwise each
    part takes its own form: «Івана Ткаченка», «pana Kowalskiego», and the
    grammar's `rewrite` makes the phrase as one says it: «Іванові
    Ткаченку», not «Іванові Ткаченкові»."""
    naming = lang.naming
    patterns, like = naming.get("forms"), naming.get("like", {})

    def form(forms: dict, case: str) -> str:
        return forms.get(case) or forms.get(like.get(case, case)) or forms["name"]

    if patterns:
        said = {}
        for case in CASES:
            # a part with a form of its own keeps it: German «Herrn Müllers»
            phrase = template.format(**{p: form(f, case) for p, f in parts.items()})
            pattern = patterns.get(case) or patterns.get(like.get(case, case)) or "{}"
            said[case] = _wrapped(pattern, phrase)
        return said
    said = {case: template.format(**{p: form(f, case) for p, f in parts.items()})
            for case in CASES}
    for pattern, replacement in naming.get("rewrite", ()):
        said = {case: re.sub(pattern, replacement, phrase) for case, phrase in said.items()}
    return said


def _wrapped(pattern, phrase: str) -> str:
    """A case's pattern around a whole name: "{}'s", «a {}»; or rules,
    the first that matches the name's end: German «Klaus'», «Annas»."""
    if isinstance(pattern, str):
        return pattern.replace("{}", phrase)
    for rule, replacement in pattern:
        if re.search(rule, phrase):
            return re.sub(rule, replacement, phrase, count=1)
    return phrase


def context(scene) -> str:
    """«child» where the scene has a mother, a father or a grandparent
    called by the word: its named people are their children."""
    from nsm.core.story import FAMILY, Concept
    kin = any(e.concept is Concept.PERSON and e.object in FAMILY
              for p in scene.props for e in p.args.values())
    # a scenario of children with no parent in it says so (`children`)
    return "child" if kin or scene.pattern in _children() else ""


@functools.cache
def _children() -> frozenset[str]:
    """The scenarios whose people are children (`children: true`)."""
    from nsm.core.story import Library
    return frozenset(name for name, s in Library.load().scenarios.items() if s.children)


# --- the text ----------------------------------------------------------------

def rename(lang: Language, text: str, rng: random.Random, context: str = "",
           marks: list | None = None) -> str:
    """A marked text told of real people: drawn by `cast`, each named in
    full the first time and as its style says after; `marks` gets the
    marks of the names drawn (`told`)."""
    return told(lang, text, cast(lang, text, rng, context), marks)


def plain(lang: Language, text: str) -> str:
    """A marked text told with the slots' own names (names.yaml), as the
    checks read it; `lang` is the language as loaded, not `marked`."""
    return told(lang, text, {slot: Called(*[_own(lang.names[slot])] * 2) for slot in slots(text)})


def _own(entry: dict) -> dict[str, str]:
    return {case: entry.get(case) or entry["name"] for case in CASES}


def told(lang: Language, text: str, people: dict[int, Called], marks: list | None = None) -> str:
    """Each marker as its person's form in its case: in full the first
    time (but not to address them), as later after. A form that starts
    with a small letter is written with a capital where a sentence
    starts. A line the euphony has been through goes through it again
    for the names now there: first a word it changed next to a marker
    («й» for «і») is put back, so it chooses again («Оля і Ярослав»).
    A line it has not been through, it does not touch. A quote of an
    earlier line is that line as it was told (`_quotes_out`).

    With `marks`, each person's first name and surname where the text
    names them the first time are added to it as free draws (`_marked`):
    what follows names them again, so only the first time is drawn."""
    if not MARKER.search(text):
        return text
    said: set[int] = set()
    variants = lang.naming.get("variants", {})
    near = _near(variants) if variants else ()
    order: list[tuple[str, int, str, bool]] = []    # this line's forms: form, slot, case, first

    def written(m: re.Match) -> str:
        slot, case = _slot(m), CASES[ord(m.group(3)) - 0x2C40]
        first = slot not in said and case != "voc"
        if first:
            said.add(slot)
        form = (people[slot].first if first else people[slot].later)[case]
        if form[:1].islower() and STARTS.search(m.string, 0, m.start()):
            form = form[:1].upper() + form[1:]
        order.append((form, slot, case, first))
        return form

    lines: list[str] = []
    turns: list[tuple[str, str]] = []      # each earlier line with a name, marked and told
    for line in text.split("\n"):
        if MARKER.search(line):
            marked = line
            euphonic = lang._euphonic(line) == line
            line, quotes = _quotes_out(line, turns)
            if euphonic:
                line = _undone(lang, line, near, variants)
            order.clear()
            line = MARKER.sub(written, line)
            if euphonic:
                line = lang._euphonic(line)
            firsts = _firsts(line, order) if marks is not None else []
            if quotes:
                firsts = [(_unquoted(line, at, quotes), slot, case, form) for at, slot, case, form in firsts]
            for n, quote in enumerate(quotes):
                line = line.replace(chr(QUOTE + n), quote)
            if marks is not None:
                marks += _marked(lang, people, len(lines), line, firsts)
            turns.append((marked, line))
        lines.append(line)
    return "\n".join(lines)


def _firsts(line: str, order: list[tuple[str, int, str, bool]]) -> list[tuple[int, int, str, str]]:
    """Where each first mention stands in the line as the euphony left
    it: (offset, slot, case, form), the forms found one after another.
    The euphony changes the words next to a name, not the name, so each
    form is found after the one before it; one it did change is left out."""
    found, at = [], 0
    for form, slot, case, first in order:
        i = line.find(form, at)
        if i < 0:
            continue
        if first:
            found.append((i, slot, case, form))
        at = i + len(form)
    return found


def _unquoted(line: str, at: int, quotes: list[str]) -> int:
    """An offset in a line with its quotes' places, in the line with the
    quotes' words put in."""
    return at + sum(len(q) - 1 for n, q in enumerate(quotes) if 0 <= line.find(chr(QUOTE + n)) < at)


def _marked(lang: Language, people: dict[int, Called], line_no: int, line: str,
            firsts: list[tuple[int, int, str, str]]) -> list:
    """The free marks of the first mentions in a told line: each first
    name and surname whose own form in the case stands once, as a word,
    in the person's form there."""
    from nsm.core.corpus import free
    out = []
    for at, slot, case, form in firsts:
        person = people[slot]
        if line[at:at + len(form)] != form:
            continue
        for part, forms in person.parts:
            own = _form(lang, forms, case)
            hits = [m.start() for m in re.finditer(rf"(?<![\w'’-]){re.escape(own)}(?![\w'’-])", form)]
            if len(hits) == 1:
                kind = "first" if part == "first" else "surname"
                out.append(free(f"name:{kind}", line_no, at + hits[0], own,
                                alternatives(lang, kind, person.gender, case)))
    return out


def _form(lang: Language, forms: dict, case: str) -> str:
    """A name's form in a case, as `declined` takes it."""
    like = lang.naming.get("like", {})
    return forms.get(case) or forms.get(like.get(case, case)) or forms["name"]


def alternatives(lang: Language, kind: str, gender: str, case: str) -> tuple[tuple[str, float], ...]:
    """What `cast` could have drawn for a first name (`kind` "first") or a
    surname of a gender, in a case: each form with its chance, the names
    of one form summed. A first name is a `rare` one at the grammar's
    rate, each list by its ring; the rule against two people sharing a
    form is left out. One tuple per language, kind, gender and case."""
    train, held = pools(lang)
    pool = held if lang.held else train
    key = (id(pool), kind, gender, case)
    if key not in _ALTS:
        if kind == "first":
            rate = float(lang.naming.get("rare", 0)) if pool.rare[gender] else 0.0
            lists = [(pool.first[gender], 1 - rate, None), (pool.rare[gender], rate, None)]
        else:
            lists = [(pool.families, 1.0, gender)]
        weights: dict[str, float] = {}
        for choices, share, g in lists:
            if not choices or not share:
                continue
            for entry, p in zip(choices, _shares(choices)):
                own = _form(lang, entry[g] if g else entry, case)
                weights[own] = weights.get(own, 0.0) + share * p
        _ALTS[key] = (pool, tuple(sorted(weights.items())))
    return _ALTS[key][1]


_ALTS: dict[tuple, tuple] = {}       # the pool kept, so the id is its own


def _shares(choices: list[dict]) -> list[float]:
    """Each name's chance on its ring (`_on_ring`): the arcs that end at
    its points; the first point's owner also takes the arc past the last."""
    points, owners = _ring(choices)
    share = [0.0] * len(choices)
    full = float(1 << 64)
    prev = 0
    for p, o in zip(points, owners):
        share[o] += (p - prev) / full
        prev = p
    share[owners[0]] += (full - prev) / full
    return share


TURN = re.compile(r"^[<>] ")            # a chat turn's mark, before what is said
QUOTE = 0xE000                          # where the n-th quote of an earlier line waits for its words
QUOTES = "\"«»‹›“”„‟‘‚"                # quotation marks; ’ and ' are apostrophes too
QUOTE_MARK = re.compile(f"[{re.escape(QUOTES)}]")


def _quotes_out(line: str, turns: list[tuple[str, str]]) -> tuple[str, list[str]]:
    """The line with each quote of an earlier line taken out, and the
    words each quote is said in: the earlier line as it was told, without
    its turn mark and its stop. A chat quotes a question in the language
    it was asked in, which need not be the line's: «Est-ce qu'Anne a un
    chien ?» quoted in a Spanish line keeps the French elision, and a
    name said in full the first time stays in full. A quote follows an
    opening quotation mark; one that turns the earlier line's own marks
    into inner ones turns them in its told words too."""
    # A match must follow a quotation mark. Most turns have none.
    if not turns or not QUOTE_MARK.search(line):
        return line, []
    quotes: list[str] = []
    for marked, told in sorted(turns, key=lambda t: len(t[0]), reverse=True):
        body, said = TURN.sub("", marked), TURN.sub("", told)
        if body[-1:] in "?!.":
            body = body[:-1]
            said = said[:-1] if said[-1:] == marked[-1:] else said
        first = MARKER.search(body)
        if not first or first.group(0) not in line or not MARKER.sub("", body).strip(" .,?!"):
            continue                       # not in the line, or a name alone: no quote to tell
        pattern = "".join("[^\\w\\s]" if _quotes(c) else re.escape(c) for c in body)
        for m in reversed(list(re.finditer(f"(?<!\\w)({pattern})(?!\\w)", line))):
            before = line[:m.start()].rstrip()
            if not before or not _quotes(before[-1]):
                continue
            inner = {a: b for a, b in zip(body, m.group(1)) if a != b}
            quotes.append(said.translate(str.maketrans(inner)))
            line = line[:m.start()] + chr(QUOTE + len(quotes) - 1) + line[m.end():]
    return line, quotes


def _quotes(c: str) -> bool:
    """A quotation mark, an inner one too; not an apostrophe."""
    return c in QUOTES


def _near(variants: dict[str, str]) -> tuple[re.Pattern, re.Pattern]:
    """A variant word right before a marker, and right after one."""
    words = "|".join(sorted(map(re.escape, variants), key=len, reverse=True))
    mark = MARKER.pattern.replace("(", "(?:")
    return (re.compile(rf"(?<![\w'’])({words})(?= {mark})"),
            re.compile(rf"(?<={mark} )({words})(?![\w'’])"))


def _undone(lang: Language, line: str, near: tuple[re.Pattern, ...],
            variants: dict[str, str]) -> str:
    """The line with each variant next to a marker as the template wrote
    it, where the euphony made it: «Оля й Ⰰ…» back to «Оля і Ⰰ…», but
    «У Ⰰ… є» stays, for no rule makes «У» of «В» before a marker."""
    for pattern in near:
        for m in reversed(list(pattern.finditer(line))):
            back = line[:m.start(1)] + variants[m.group(1)] + line[m.end(1):]
            if lang._euphonic(back) == line:
                line = back
    return line


# --- the same people in two languages ----------------------------------------

def same_key(lang: Language, name: str) -> str:
    """A name as Latin letters write it, accents left out: how a name is
    found in another language's list. The letters come from the
    grammar's `translate: latin`; a language with none writes in Latin."""
    latin = lang.translate.get("latin", {})
    written = "".join(latin.get(c, c) for c in name.lower())
    return "".join(c for c in unicodedata.normalize("NFD", written)
                   if unicodedata.category(c) != "Mn")


def same_names(a: Language, b: Language) -> dict[str, list[tuple[dict, dict]]]:
    """First names both languages list, by gender: (a's entry, b's entry),
    the same name as each list writes it («Адам» and "Adam", «Inés» and
    «Інес»). Only names neither language holds out, so a record told of
    them stays out of `probe` in both."""
    key = (id(a), id(b))
    if key not in _SAME:
        found: dict[str, list[tuple[dict, dict]]] = {"m": [], "f": []}
        mine, theirs = pools(a)[0], pools(b)[0]
        for g in found:
            other: dict[str, dict] = {}
            for entry in theirs.first[g] + theirs.rare[g]:
                other.setdefault(same_key(b, entry["name"]), entry)
            found[g] = [(entry, other[k]) for entry in mine.first[g] + mine.rare[g]
                        if (k := same_key(a, entry["name"])) in other]
        _SAME[key] = (a, b, found)        # the languages kept, so the ids are their own
    return _SAME[key][2]


_SAME: dict[tuple[int, int], tuple[Language, Language, dict]] = {}


def told_both(a: Language, text_a: str, b: Language, text_b: str,
              rng: random.Random) -> tuple[str, str]:
    """Two marked texts of the same scene told of the same people, each in
    its own language: for each slot a first name both languages list
    (`same_names`), in each language's own forms, and no surname or
    title, which a translation would have to carry over."""
    table = same_names(a, b)
    taken_a: set[str] = set()
    taken_b: set[str] = set()
    people_a: dict[int, Called] = {}
    people_b: dict[int, Called] = {}
    for slot in slots(text_a + "\n" + text_b):
        choices = table[a.names[slot]["gender"]]
        for _ in range(TRIES):
            entry_a, entry_b = choices[rng.randrange(len(choices))]
            if not (_forms_of(entry_a) & taken_a or _forms_of(entry_b) & taken_b):
                break
        else:
            raise ValueError("no name pair left that shares no form with the others")
        taken_a |= _forms_of(entry_a)
        taken_b |= _forms_of(entry_b)
        said_a = declined(a, "{first}", {"first": entry_a})
        said_b = declined(b, "{first}", {"first": entry_b})
        people_a[slot] = Called(said_a, said_a)
        people_b[slot] = Called(said_b, said_b)
    return told(a, text_a, people_a), told(b, text_b, people_b)
