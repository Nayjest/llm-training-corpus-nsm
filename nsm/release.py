"""Build the published datasets in `datasets/`: deterministic, deduplicated.

    python -m nsm.release                      # all languages
    python -m nsm.release --lang uk --stories 5000

Stories are drawn in chunks with a fixed seed until `--stories` unique
texts are collected or `--max-draws` is spent. Every language gets the
arithmetic records, one pass over the sums; the records of every other
`ONE_PASS` type (every type of `core/kinds.py` but the talks),
one pass each; and the talks: `TALK_DRAWS` draws in `TALK_CHUNKS` seeds
of their own, deduplicated. The grouped adapters add complete multi-turn
dialogues, contrast families, role interventions, object swaps, guided
questions, composed events and cross-domain lessons in their own splits.
Ukrainian also gets the dictionary records (defrule,
define, name, newword): `defrule` from 20,000 draws, the word-bound
types from 1,000 passes over the dictionary, both deduplicated and
capped: at most `DICTIONARY_CAP` records of a type about one word, the
first drawn. A record not closed over the lexicon is dropped, and every
text is kept once, so no text is in two splits. Each record goes to
`train` or `valid` by a hash of its text with the slots' own names, so
the split stays stable when the dataset grows or its people are named
anew; a card's definitions always go to `train`, so train
never says a card's word without its meaning. A record whose text shows what is held out goes to
`probe` instead, so train never has it: a `PROBE` combination, a word of
the `HELD_CARDS`, a thing of `HELD_SCENES` in its scenario, or a
held-out name or surname (one in `names.HELD_EVERY`, and those of
names.yaml marked `held_out`; `NAME_DRAWS` stories are told of people
with those names for the probe). A record is told of people of its own
(core/names.py); two records that differ in their names alone are one. Records are ordered by level, the
highest level of the concepts a record says (`nsm.concepts.level_of`),
a level's definitions before its other records; within that, by a hash
of where they were drawn (chunk seed and draw): a record whose text
changes keeps its place, the rest keep theirs, and a release diff shows
the changed lines rather than a reshuffle.

The chunks, the defrule draws and the dictionary passes have seeds of
their own, so they run in parallel, one process per core, and are merged
in seed order: the bytes are the same as one after another.

Per language, in `datasets/<lang>/`:

  train.txt         training text, records separated by a blank line
  valid.txt         held-out records (about 1 in 20), same format
  probe.txt         records with combinations train never shows
  records.yaml      every record with its type, layer, word and split
  sample.yaml       one record of each type

and `datasets/stats.json` plus the size and coverage tables in
`datasets/README.md` and in `docs/datasets.md` (between the
`dataset-stats` and `coverage` markers). Coverage (`nsm/coverage.py`): stories per pack,
objects named, and in Ukrainian the NSM primes said.
Plain UTF-8 with LF, so the files read and diff as text. Same
arguments, same bytes.

The version is the newest heading of `datasets/CHANGELOG.md`, the one
file of `datasets/` written by hand (`nsm/version.py`); `stats.json`
names it, with the sha256 of every file of the language folders.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
import zlib
from collections import Counter, deque
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache
from itertools import chain, islice
from pathlib import Path
from typing import Generator, Iterable

from nsm import coverage, version
from nsm.__main__ import build
from nsm.core import facts as arithmetic_facts
from nsm.core import meaning, yamlio
from nsm.core import names as naming
from nsm.core.kinds import GROUPED, RECORDS
from nsm.core.corpus import Item
from nsm.core.realize import NOT_CASES, Language
from nsm.core.story import Library
from nsm.lexicon.model import Lexicon

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "datasets"
PAGE = REPO / "docs" / "datasets.md"     # the size, level and coverage tables
SIZE = ("<!-- dataset-stats:start -->", "<!-- dataset-stats:end -->")
COVERAGE = ("<!-- coverage:start -->", "<!-- coverage:end -->")
LEVELS = ("<!-- dataset-levels:start -->", "<!-- dataset-levels:end -->")
RARE = 10                   # a prime said fewer times than this is listed
CHUNK = 5000                # scenes drawn per call to `build`
VALID_EVERY = 20            # 1 record in 20 goes to `valid`
# Held out of train and valid altogether, so `probe` asks what train
# never shows. A record goes there when its text shows it: a scene with
# a red cup whose record only asks «Де чашка?» stays in train.
#
# Combinations: train shows green things and books, red things and
# cups, but never a green book or a red cup; it shows 3, 4 and 7 in other
# sums, never 3 + 4 = 7; the times table without 6 × 7 and 42 ÷ 6. A
# model that composes answers these; one that memorizes does not.
PROBE = frozenset({"book:green", "cup:red", "apple:yellow", "sum:3+4", "sum:2+6",
                   "mul:6x7"})
# Words train never says: these cards' definitions, in every language,
# and any record that says the word in any form. No other card names
# them, so the rest of the definitions stay in train.
HELD_CARDS = ("invent", "medicine", "loop")
# Scenarios train never tells with this thing: a false belief about a
# key, a moved box with a book in it. Keys and books stay in the other
# scenarios, and these scenarios with the other things.
HELD_SCENES = (("false_belief", "key"), ("box_moved", "book"))
NAME_DRAWS = 400            # stories told of people with held-out names, for `probe`:
                            # nearly every one names someone, so about as many
NAME_SEED = 1               # their seed, past the chunks' (multiples of CHUNK)
PARTS = ("train", "valid", "probe")
HELD_STRUCTURED = "structured:held"   # a structured record that shows a hold-out of schemas.yaml
BRACED = {"structured"}       # types whose texts may hold braces: JSON
DICTIONARY = ["define", "name", "newword"]
UK_EXTRA = {"defrule", *DICTIONARY}
DEFINITIONS = {"meaning", *UK_EXTRA}     # first among the records of their level
ONE_PASS = tuple(kind for kind in RECORDS if kind != "talk")     # a talk is drawn like a story
NOT_STORIES = {*ONE_PASS, "talk", *UK_EXTRA, *GROUPED}
DEFRULE_DRAWS = 20_000      # three words reach the cap by 1,800; «знайти»
                            # has about 125 texts, the last ones rare
DICTIONARY_PASSES = 1000    # `newword` reaches the cap near 420 passes,
                            # `define` of «знайти» and «шукати» keeps growing
DICTIONARY_CAP = 300        # records of one type about one word: with 50
                            # names «сховати» alone had 10,381 `defrule`
TALK_DRAWS = 4000           # talks per language, before repeats are dropped
TALK_CHUNKS = 8             # in this many seeds, one process each
WORD = re.compile(r"\w+(?:['’]\w+)*")
Results = Generator[list[Item], None, None]


@cache
def loaded(lang: str, held: bool = False) -> tuple:
    """The language, library and lexicon, loaded once per process; with
    `held`, the language tells of the held-out names."""
    language = Language.load(lang)
    return (language.with_held_names() if held else language, Library.load(),
            Lexicon.load() if lang == "uk" else None)


def closed(types: list[str], lang: str, n: int, seeds: Iterable[int],
           held: bool = False, cap: int = 0, marks: bool = False) -> list[Item]:
    """Closed records of `build` for each seed in turn, the first of each
    text only; with `cap`, at most `cap` of a type about one word; with
    `marks`, with their marks (`Item.marks`), the texts the same. Runs
    in a worker process."""
    seen: dict[str, Item] = {}
    about: Counter[tuple[str, str]] = Counter()
    for seed in seeds:
        for i, item in enumerate(build(types, lang, n, 99, seed, loaded=loaded(lang, held), marks=marks)):
            item.draw = f"{'+'.join(types)}:{seed}:{i}"
            if not item.closed or item.plain in seen:
                continue
            if cap and item.word:
                if about[item.type, item.word] >= cap:
                    continue
                about[item.type, item.word] += 1
            seen[item.plain] = item
    return list(seen.values())


def in_order(pool: Executor, calls: Iterable[tuple], wave: int) -> Results:
    """`closed(*call)` for each call, results in order. A wave of `wave`
    calls starts at once, the next when the reader has taken it all; what
    the reader leaves unread is cancelled."""
    calls = iter(calls)
    running = deque(pool.submit(closed, *c) for c in islice(calls, wave))

    def results():
        try:
            while running:
                yield running.popleft().result()
                if not running:
                    running.extend(pool.submit(closed, *c) for c in islice(calls, wave))
        finally:
            for future in running:
                future.cancel()
    return results()


def chunks(pool: Executor, lang: str, target: int, max_draws: int,
           seed: int) -> Results:
    """Chunks of drawn stories, the first wave started now: enough
    chunks for `target` if one in six repeats."""
    wave = -(-target * 6 // (5 * CHUNK))
    return in_order(pool, ((["stories"], lang, CHUNK, [seed + draws])
                           for draws in range(0, max_draws, CHUNK)), wave)


def stories(drawn: Results, target: int):
    """Unique closed stories, and the uniqueness curve [(draws, unique)]:
    unique as `unique` reads them, so two that differ in their names
    alone are one and the target is met with stories that differ."""
    seen: dict[str, Item] = {}
    texts: set[str] = set()
    curve, draws = [], 0
    for chunk in drawn:
        for item in chunk:
            if (item.plain or item.text) not in seen and item.text not in texts:
                seen[item.plain or item.text] = item
                texts.add(item.text)
        draws += CHUNK
        curve.append((draws, len(seen)))
        if len(seen) >= target:
            break
    drawn.close()
    return list(seen.values())[:target], curve


def dictionary(pool: Executor, seed: int) -> list[Future]:
    """Ukrainian dictionary records, started now: the defrule draws (one
    process: a word's records are capped in the order drawn) and the
    passes over the dictionary."""
    return [pool.submit(closed, ["defrule"], "uk", DEFRULE_DRAWS, [seed], False,
                        DICTIONARY_CAP),
            pool.submit(closed, DICTIONARY, "uk", 0, range(seed, seed + DICTIONARY_PASSES),
                        False, DICTIONARY_CAP)]


def talks(pool: Executor, lang: str, seed: int) -> list[Future]:
    """A language's talks, started now: chunks with seeds of their own,
    so the stories are the same with talks or without them."""
    per = TALK_DRAWS // TALK_CHUNKS
    return [pool.submit(closed, ["talk"], lang, per, [seed + i]) for i in range(TALK_CHUNKS)]


def named(pool: Executor, lang: str, seed: int) -> Future:
    """Stories told of people named from the held-out names, started
    now; the release keeps those that say one, for `probe`."""
    return pool.submit(closed, ["stories"], lang, NAME_DRAWS, [seed + NAME_SEED], True)


def merged(parts: list[Future]) -> list[Item]:
    """The parts in order, each text once."""
    return unique(item for part in parts for item in part.result())


def unique(items: Iterable[Item]) -> list[Item]:
    """Each text once, the first drawn: a text in two splits would show
    train what valid or probe asks. Two texts that differ in their names
    alone (`Item.plain`) are one; so are two stories that the people
    drawn for them made the same text («Петро знайшов ключ» and «Тарас
    знайшов ключ», both told of one Никифор), as `split_of` would not
    see them as one."""
    plains: set[str] = set()
    texts: set[str] = set()
    out = []
    for item in items:
        plain = item.plain or item.text
        if plain not in plains and item.text not in texts:
            plains.add(plain)
            texts.add(item.text)
            out.append(item)
    return out


def said(forms: Iterable[str]) -> re.Pattern | None:
    """Any of the forms as a whole word, in any case."""
    forms = sorted({f for f in forms if f}, key=len, reverse=True)
    if not forms:
        return None
    return re.compile(r"(?<![\w'’])(?:" + "|".join(map(re.escape, forms)) + r")(?![\w'’])",
                      re.I)


def stem(word: str, code: str) -> str:
    """A held word's longest token, its ending cut (grammar `stem_cut`):
    «винайти» → «винай» finds «винайшов»; English keeps the token,
    "invent" finds "invented"."""
    token = max(WORD.findall(word.lower()), key=len)
    if code == "fr" and token == "boucle":
        return "boucl"  # boucle, boucles, boucler, etc., but not bouche (mouth)
    cut = Language.load(code).stem_cut
    return token[:max(4, len(token) - cut)] if cut else token


@dataclass(frozen=True)
class Held:
    """What a language's text must not show train, as patterns over the
    text: a held combination's colour, a held card's word, a held
    scenario's thing, a held-out name."""
    traits: dict[str, re.Pattern]       # "book:green" → the colour's forms
    cards: frozenset[str]               # the held cards' words (a record's `word`)
    words: re.Pattern | None            # those words with any ending
    scenes: dict[str, re.Pattern]       # scenario → its held thing's forms
    names: frozenset[str]               # every form of the held-out names, lower case
    facts: frozenset[str] = frozenset()  # the held arithmetic facts: "sum:3+4", "mul:6x7"
    lang: Language | None = None        # to read a fact said in words

    @classmethod
    def of(cls, lang: Language) -> Held:
        traits = {}
        for tag in PROBE:
            value = tag.split(":")[1]
            if value in lang.properties:
                word = lang.properties[value]
                traits[tag] = said(word["stem"] + ending for table in
                                   lang.declension[word["type"]].values()
                                   for ending in table.values())
        cards = frozenset(w for e in meaning.entries(lang.code) if e.id in HELD_CARDS
                          for w in (e.word, *e.also))
        words = re.compile("|".join(rf"(?<![\w'’]){re.escape(stem(w, lang.code))}\w*"
                                    for w in sorted(cards)), re.I) if cards else None
        scenes = {scenario: said(v for k, v in lang.objects[thing].items()
                                 if k not in NOT_CASES and isinstance(v, str))
                  for scenario, thing in HELD_SCENES if thing in lang.objects}
        names = frozenset(form.lower() for form in naming.held_forms(lang))
        facts = frozenset(tag for tag in PROBE if tag.startswith(("sum:", "mul:")))
        return cls(traits, cards, words, scenes, names, facts, lang)

    def named(self, text: str) -> bool:
        """Whether the text names someone by a held-out name: word by
        word, for they are thousands."""
        return not self.names.isdisjoint(WORD.findall(text.lower()))

    def shows_fact(self, text: str) -> bool:
        """Whether the text says a held fact anywhere, a step included:
        the ring's «4+3=7», an answer's «7 - 4 = 3», «сім мінус чотири»."""
        if not self.facts:
            return False
        if not self.facts.isdisjoint(arithmetic_facts.in_digits(text)):
            return True
        return self.lang is not None and not self.facts.isdisjoint(arithmetic_facts.in_words(self.lang, text))

    def shows(self, item: Item) -> bool:
        text = item.text
        # a structured record says what of §7 it shows: a held schema, a
        # held conversion pair, a held task–format cell, a held size
        if HELD_STRUCTURED in item.tags:
            return True
        if any(tag in PROBE and (tag not in self.traits or self.traits[tag].search(text))
               for tag in item.tags):
            return True
        if self.shows_fact(text):
            return True
        if item.word in self.cards or (self.words and self.words.search(text)):
            return True
        if any(f"scene:{scenario}" in item.tags and thing.search(text)
               for scenario, thing in self.scenes.items()):
            return True
        return self.named(text)


def order_of(item: Item, seed: int) -> tuple[float, bool, int, bytes]:
    """A record's place in the release: by its level, the definitions of
    a level before its other records, a definition after those of the
    cards it names on its own level (by the card's depth), and within
    that by a hash of where the record was drawn alone, not of its text
    or of the records around it."""
    return (item.layer, item.type not in DEFINITIONS, item.rank,
            hashlib.blake2b(f"{seed}:{item.draw}".encode("utf-8"), digest_size=8).digest())


def add_groups(items: list[Item], groups: Iterable, held: Held) -> dict:
    """Keep family splits and all siblings together. Existing records take
    precedence. A held practice example invalidates its group, since moving
    the group to probe would expose it to the live practice generator."""
    texts = {i.text for i in items}
    plains = {i.plain or i.text for i in items}
    seen = set()
    counts = {kind: Counter() for kind in GROUPED}
    for part, key, group in groups:
        if part not in PARTS or not group or not key or key in seen:
            raise ValueError(f"invalid group {key!r} in {part}")
        seen.add(key)
        kind = group[0].type
        if any(i.type != kind or not i.closed or not i.text.strip() or "\n\n" in i.text for i in group):
            raise ValueError(f"invalid record in {key}")
        tally = counts[kind]
        tally["generated"] += len(group)
        if part != "probe" and any(held.shows(i) for i in group):
            tally["held"] += len(group)
            continue
        new_texts = {i.text for i in group}
        new_plains = {i.plain or i.text for i in group}
        if (len(new_texts) != len(group) or len(new_plains) != len(group)
                or not texts.isdisjoint(new_texts) or not plains.isdisjoint(new_plains)):
            tally["duplicate"] += len(group)
            continue
        texts.update(new_texts)
        plains.update(new_plains)
        for j, item in enumerate(group):
            item.draw = f"{key}:{j}"
            item.tags = item.tags | {f"group:{key}", f"split:{part}"}
        items.extend(group)
        tally[part] += len(group)
    return {k: dict(v) for k, v in counts.items()}


def split_of(item: Item, held: Held) -> str:
    """`probe` for what is held out; a card's definition, both ways, to
    `train`: a split by text once put both of `fair` in `valid` while 103
    train records said «That's not fair!»; the rest by a hash of the text
    as `unique` reads it, with the slots' own names, so the people a
    record is told of do not move it from one split to the other. A
    counted record (clock or calendar) is split by the direct question
    it ends with, so it and that question's own record do not fall in
    different splits."""
    if held.shows(item):
        return "probe"
    if item.type in GROUPED:
        return next(part for part in PARTS if f"split:{part}" in item.tags)
    # A passage is either withheld in every position and every language,
    # or practice, including its inverse (choose a word given the passage).
    if "book:validation" in item.tags or "access:validation" in item.tags:
        return "valid"
    if "book:practice" in item.tags or "access:practice" in item.tags:
        return "train"
    if item.type == "meaning":
        return "train"
    text = item.plain or item.text
    if item.type in ("clock", "calendar"):
        # a worked record is its plain questions one after another: it is
        # held out with any of them, so no held-out question and answer
        # stands whole inside a training record
        lines = text.split("\n")
        pairs = ["\n".join(lines[i:i + 2]) for i in range(0, len(lines) - 1, 2)]
        held = any(zlib.crc32(p.encode("utf-8")) % VALID_EVERY == 0 for p in pairs)
        return "valid" if held else "train"
    return "valid" if zlib.crc32(text.encode("utf-8")) % VALID_EVERY == 0 else "train"


def total(s: dict, key: str) -> int:
    """A size summed over the parts a language has."""
    return sum(s[part][key] for part in PARTS if part in s)


def write_text(path: Path, text: str) -> int:
    """Write UTF-8 with LF line ends; returns the size in bytes."""
    path.write_text(text, encoding="utf-8", newline="\n")
    return path.stat().st_size


def gzipped(text: str) -> int:
    """Size after `gzip -9` — how much information the text really holds."""
    return len(gzip.compress(text.encode("utf-8"), compresslevel=9, mtime=0))


def group_adapters():
    """Generators used by every release, in duplicate resolution order."""
    from nsm import (booking_release, branch_release, cancellation_release, composed_release,
                     guided_release, lesson_release, role_release, transfer_release)
    return (transfer_release, branch_release, role_release, guided_release,
            composed_release, lesson_release, booking_release, cancellation_release)


def release(lang: str, target: int, drawn: Results,
            extra: list[Future], names: Future, seed: int) -> dict:
    held = Held.of(Language.load(lang))
    items, curve = stories(drawn, target)
    sums = build(list(ONE_PASS), lang, 0, 99, seed)
    for kind in ONE_PASS:
        for i, item in enumerate(s for s in sums if s.type == kind):
            item.draw = item.draw or f"{kind}:{i}"
    items += sums
    items += merged(extra)
    items = unique(items)
    # told of other people, a story train has is new to probe: it asks
    # whether a name never seen is read as well as a known one
    items += unique(item for item in names.result() if held.named(item.text))
    groups = chain.from_iterable(m.groups(lang, seed) for m in group_adapters())
    families = add_groups(items, groups, held)
    for kind, counts in families.items():
        if not counts.get("train"):
            raise ValueError(f"{lang}: no training records for {kind}: {counts}")
    # a slot left in a template; JSON writes braces of its own
    broken = [i for i in items if i.type not in BRACED and ("{" in i.text or "}" in i.text)]
    if broken:
        raise SystemExit(f"{lang}: unfilled slot in {broken[0].type}: {broken[0].text}")
    items.sort(key=lambda item: order_of(item, seed))

    folder = OUT / lang
    folder.mkdir(parents=True, exist_ok=True)
    parts: dict[str, list[str]] = {part: [] for part in PARTS}
    records = []
    for item in items:
        part = split_of(item, held)
        parts[part].append(item.text)
        record = {"type": item.type, "split": part, "layer": item.layer}
        if item.word:
            record["word"] = item.word
        if item.tags:
            record["tags"] = sorted(item.tags)
        record["text"] = item.text
        records.append(record)

    stats = {"records": len(items), "draws": curve[-1][0], "curve": curve, "groups": families}
    for part, texts in parts.items():
        text = "\n\n".join(texts) + "\n"
        stats[part] = {"records": len(texts), "chars": len(text),
                       "bytes": write_text(folder / f"{part}.txt", text),
                       "gz_bytes": gzipped(text)}
    stats["records_bytes"] = write_text(
        folder / "records.yaml", yamlio.dumps(records, block_keys=frozenset({"text"})))

    every = "\n\n".join(i.text for i in items)
    words = [w.lower() for w in WORD.findall(every)]
    stats["words"] = len(words)
    stats["vocabulary"] = len(set(words))
    stats["alphabet"] = len(set(every))
    stats["types"] = dict(sorted(Counter(i.type for i in items).items()))
    stats["layers"] = {str(k): n for k, n in sorted(Counter(i.layer for i in items).items())}
    library = Library.load()
    stats["packs"] = coverage.packs(items, library)
    stats["objects"] = coverage.objects(Language.load(lang), library, set(words))
    if lang == "uk":
        stats["primes"] = coverage.primes(words, Lexicon.load())

    first: dict[str, dict] = {}
    for record in records:
        first.setdefault(record["type"], record)
    write_text(folder / "sample.yaml",
               yamlio.dumps([first[t] for t in sorted(first)],
                            block_keys=frozenset({"text"})))
    return stats


def num(n: int) -> str:
    return f"{n:,}" if n else "—"


def kb(n: int) -> str:
    return f"{n / 1024:,.0f} KB" if n < 1024 ** 2 else f"{n / 1024 ** 2:,.1f} MB"


def size_table(stats: dict) -> str:
    """The Markdown table shared by datasets/README.md and docs/datasets.md."""
    langs = stats["languages"]
    rows = [
        "| | " + " | ".join(f"`{code}`" for code in langs) + " |",
        "|---|" + "---:|" * len(langs),
    ]

    def row(title, value):
        rows.append(f"| {title} | " + " | ".join(value(s) for s in langs.values()) + " |")

    row("records (train + valid + probe)", lambda s: " + ".join(
        f"{s[part]['records']:,}" for part in PARTS if part in s))
    row("unique stories", lambda s: num(sum(n for t, n in s["types"].items()
                                           if t not in NOT_STORIES)))
    row("arithmetic records", lambda s: num(s["types"].get("arithmetic", 0)))
    row("clock records", lambda s: num(s["types"].get("clock", 0)))
    row("calendar records", lambda s: num(s["types"].get("calendar", 0)))
    row("explanation records", lambda s: num(s["types"].get("explain", 0)))
    row("science records", lambda s: num(s["types"].get("science", 0)))
    row("measure records", lambda s: num(s["types"].get("measure", 0)))
    row("geography records", lambda s: num(s["types"].get("geography", 0)))
    row("history records", lambda s: num(s["types"].get("history", 0)))
    row("grid records", lambda s: num(s["types"].get("grid", 0)))
    row("shape records", lambda s: num(s["types"].get("shape", 0)))
    row("number records", lambda s: num(s["types"].get("numbers", 0)))
    row("logic records", lambda s: num(s["types"].get("logic", 0)))
    row("relation records", lambda s: num(s["types"].get("relation", 0)))
    row("sequence records", lambda s: num(s["types"].get("sequence", 0)))
    row("mind records", lambda s: num(s["types"].get("mind", 0)))
    row("episode records", lambda s: num(s["types"].get("episode", 0)))
    row("prediction records", lambda s: num(s["types"].get("predict", 0)))
    row("steps records", lambda s: num(s["types"].get("steps", 0)))
    row("estimate records", lambda s: num(s["types"].get("estimate", 0)))
    row("people records", lambda s: num(s["types"].get("people", 0)))
    row("proper-name records", lambda s: num(s["types"].get("propername", 0)))
    row("figure records", lambda s: num(s["types"].get("figure", 0)))
    row("game records", lambda s: num(s["types"].get("game", 0)))
    row("program records", lambda s: num(s["types"].get("program", 0)))
    row("word records", lambda s: num(s["types"].get("words", 0)))
    row("spelling records", lambda s: num(s["types"].get("spelling", 0)))
    row("symbolic records", lambda s: num(s["types"].get("symbolic", 0)))
    row("application records", lambda s: num(s["types"].get("application", 0)))
    row("vocabulary records", lambda s: num(s["types"].get("vocabulary", 0)))
    row("access records", lambda s: num(s["types"].get("access", 0)))
    row("definition records", lambda s: num(s["types"].get("meaning", 0)))
    row("talk records", lambda s: num(s["types"].get("talk", 0)))
    row("translation records", lambda s: num(s["types"].get("translate", 0)))
    row("pretend records", lambda s: num(s["types"].get("pretend", 0)))
    row("transfer records", lambda s: num(s["types"].get("transfer", 0)))
    for kind in GROUPED:
        row(f"{kind} records", lambda s: num(s["types"].get(kind, 0)))
    row("structured records", lambda s: num(s["types"].get("structured", 0)))
    row("instruction records", lambda s: num(s["types"].get("instruct", 0)))
    row("dictionary records (uk only)", lambda s: num(sum(
        n for t, n in s["types"].items() if t in UK_EXTRA)))
    row("scenes drawn", lambda s: f"{s['draws']:,}")
    row("new texts in last chunk", lambda s: f"{novelty(s['curve']):.0%}")
    row("characters", lambda s: f"{total(s, 'chars'):,}")
    row("words (tokens)", lambda s: f"{s['words']:,}")
    row("distinct word forms", lambda s: f"{s['vocabulary']:,}")
    row("distinct characters", lambda s: f"{s['alphabet']}")
    row("UTF-8 size", lambda s: kb(total(s, 'bytes')))
    row("same text after `gzip -9`", lambda s: kb(total(s, 'gz_bytes')))
    return "\n".join(rows)


def coverage_table(stats: dict) -> str:
    """Stories per pack, objects named, primes said — shared by datasets/README.md
    and docs/datasets.md."""
    langs = stats["languages"]
    packs = [s.get("packs", {}) for s in langs.values()]
    names = sorted({p for found in packs for p in found},
                   key=lambda p: (-sum(found.get(p, 0) for found in packs), p))
    rows = ["| stories per pack | " + " | ".join(f"`{c}`" for c in langs) + " |",
            "|---|" + "---:|" * len(langs)]
    for name in names:
        rows.append(f"| `{name}` | " + " | ".join(
            f"{found.get(name, 0):,} ({found.get(name, 0) / (sum(found.values()) or 1):.0%})"
            for found in packs) + " |")
    rows.append("| objects named | " + " | ".join(
        f"{s['objects']['named']} of {s['objects']['of']}" if "objects" in s else "—"
        for s in langs.values()) + " |")
    text = "\n".join(rows)
    never = sorted({o for s in langs.values() for o in s.get("objects", {}).get("never", [])})
    if never:
        text += f"\n\nObjects never named: {', '.join(never)}."
    primes = (langs.get("uk") or {}).get("primes")
    if primes:
        unsaid = [p for p, n in primes.items() if not n]
        rare = [f"{p} ({n})" for p, n in primes.items() if 0 < n < RARE]
        text += (f"\n\nNSM primes said in `uk`: {len(primes) - len(unsaid)} of {len(primes)}, "
                 f"counted by exponent, so a count is an upper bound: «мала» is SMALL "
                 f"and also \"she had\". Never: {', '.join(unsaid) or 'none'}. "
                 f"Fewer than {RARE} times: {', '.join(rare) or 'none'}.")
    return text


def layer_table(stats: dict) -> str:
    """Records per level, shared by datasets/README.md and docs/datasets.md."""
    langs = stats["languages"]
    levels = sorted({k for s in langs.values() for k in s.get("layers", {})}, key=float)
    rows = ["| level | " + " | ".join(f"`{c}`" for c in langs) + " |",
            "|---|" + "---:|" * len(langs)]
    for level in levels:
        rows.append(f"| {level} | " + " | ".join(
            f"{s.get('layers', {}).get(level, 0):,} "
            f"({s.get('layers', {}).get(level, 0) / (s['records'] or 1):.0%})"
            for s in langs.values()) + " |")
    return "\n".join(rows)


def novelty(curve: list) -> float:
    """Share of new texts in the last chunk: how far from saturation we stopped."""
    if len(curve) < 2:
        return curve[0][1] / curve[0][0]
    (d0, u0), (d1, u1) = curve[-2], curve[-1]
    return (u1 - u0) / (d1 - d0)


def type_table(stats: dict) -> str:
    langs = stats["languages"]
    names = sorted({t for s in langs.values() for t in s["types"]})
    rows = ["| type | " + " | ".join(f"`{c}`" for c in langs) + " |",
            "|---|" + "---:|" * len(langs)]
    for name in names:
        rows.append(f"| `{name}` | " + " | ".join(
            num(s["types"].get(name, 0)) for s in langs.values()) + " |")
    return "\n".join(rows)


def dataset_readme(stats: dict) -> str:
    books = ""
    if isinstance(stats.get("book_supplement"), list):
        books = """
The book mix includes [constitutional texts](../civilization_books/CONSTITUTIONS.md)
and [Spanish and Ukrainian readings](../civilization_books/READINGS.md).
`book_supplement` lists the extra indexes in order with their SHA-256 digests.
"""
    elif "book_supplement" in stats:
        books = """
The book mix also uses the [constitutional texts](../civilization_books/CONSTITUTIONS.md).
`book_supplement` pins the extra training index by path and SHA-256.
The six generated language folders and the held-out books are independent
of this addition.
"""
    return f"""# Datasets

Version **{stats['version']}**. What each version changed is in
[CHANGELOG.md](CHANGELOG.md).

Generated by `python -m nsm.release` (seed {stats['seed']}, up to
{stats['target']:,} unique stories per language). Do not edit by hand:
rebuild instead. The changelog is the one file written by hand: its
newest heading is the version, and a pull request that changes the
datasets adds one. Same code, changelog and arguments give the same
bytes.

## Files

Per language, in `<lang>/`:

| File | Content |
|---|---|
| `train.txt` | training text: records separated by one blank line, LF, UTF-8 |
| `valid.txt` | Held-out records in the same format. Book vocabulary uses independent passages reserved before combination. Access groups selected products, hidden pairs, comparisons, lists, gaps and situations across wordings. Other access records and definitions stay in train unless held for probe. Otherwise `crc32(text) % {VALID_EVERY} == 0` on text with names.yaml's names, a worked clock or calendar record held out with any of its question-and-answer pairs. |
| `probe.txt` | records that show what train never shows: the combinations {', '.join(f'`{p}`' for p in sorted(PROBE))}; the words of the cards {', '.join(f'`{c}`' for c in HELD_CARDS)}; {', '.join(f'`{s}` with `{t}`' for s, t in HELD_SCENES)}; the structured records that show a hold-out of `nsm/core/structured/schemas.yaml` (`structured:held`); the held-out names |
| `records.yaml` | every record with `type`, `split`, `layer`, `word`, `tags`, `text` |
| `sample.yaml` | the first record of each type — small enough to read in the browser |

`stats.json` holds the numbers below plus the uniqueness curve
(scenes drawn → unique stories) for each language, the version, and the
sha256 of every file of the language folders (`sha256`), so a model
trained on these files can say which bytes it read.

The `access` records in the text files are the bounded pass. Each
language's `access_pool` pins the seed, split sizes and SHA-256 of the
complete inventory. [Training](../training/README.md#access-rotation)
rebuilds it and rotates eligible questions over ten epochs. Reading
`train.txt` alone gives the fixed pass.

All [grouped records](../docs/records.md#grouped-release-records) have a `group:` tag.
All members of a group share a split. The `groups` entry for each language
in `stats.json` counts candidate records, records excluded with their
group, and published records by split. The standard trainer reads dialogues,
object swaps, role interventions, guided questions, composed events and lessons
directly. It draws fresh contrast families in spare space in place of the fixed
contrast sample.
{books}
```python
from pathlib import Path
records = Path("datasets/en/train.txt").read_text(encoding="utf-8").split("\\n\\n")
```

## Size

{size_table(stats)}

## Records per type

{type_table(stats)}

## Records per level

Records come in level order: a record's level is the highest level of
the concepts it says, and a level's definitions come before its other
records.

{layer_table(stats)}

## Coverage

{coverage_table(stats)}
"""


def update_page(stats: dict) -> None:
    """Refresh the size and coverage tables in docs/datasets.md, where it
    has their markers."""
    if not PAGE.exists():
        return
    text = PAGE.read_text(encoding="utf-8")
    for (start, end), table in ((SIZE, size_table), (LEVELS, layer_table),
                                (COVERAGE, coverage_table)):
        if start in text and end in text:
            head, rest = text.split(start, 1)
            _, tail = rest.split(end, 1)
            text = f"{head}{start}\n{table(stats)}\n{end}{tail}"
    write_text(PAGE, text)


def book_supplement(number: str) -> dict | list[dict] | None:
    """Keep earlier releases and their saved manifest digests reproducible."""
    release = version.parts(number)
    if release < (0, 29, 0):
        return None

    def pin(name: str) -> dict:
        manifest = f"quality/{name}.jsonl"
        content = (REPO / "civilization_books" / manifest).read_bytes()
        return {"manifest": manifest, "sha256": hashlib.sha256(content).hexdigest()}

    constitutions = pin("constitutions")
    if release < (0, 31, 0):
        return constitutions
    return [constitutions, pin("readings")]


def write_metadata(stats: dict) -> None:
    """Pin all inputs selected by this release, including optional book text."""
    stats["sha256"] = version.checksums(stats["languages"], OUT)
    if supplement := book_supplement(stats["version"]):
        stats["book_supplement"] = supplement
    write_text(OUT / "stats.json", json.dumps(stats, ensure_ascii=False, indent=1) + "\n")
    write_text(OUT / "README.md", dataset_readme(stats))
    update_page(stats)


def main() -> None:
    from nsm.core.access.pool import pin
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lang", default="", help="comma-separated; all by default")
    ap.add_argument("--stories", type=int, default=25_000,
                    help="unique stories per language")
    ap.add_argument("--max-draws", type=int, default=200_000,
                    help="give up after this many scenes per language")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    stats_path = OUT / "stats.json"
    old = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    langs = a.lang.split(",") if a.lang else Language.available()
    stats = {"version": version.newest(), "seed": a.seed, "target": a.stories,
             "packs": sorted(Library.load().packs),
             "languages": {code: old.get("languages", {}).get(code) for code in
                           sorted(set(langs) | set(old.get("languages", {})))}}
    with ProcessPoolExecutor() as pool:
        # the dictionary (its defrule draws are the longest task), the
        # talks and every language's first chunks start at once; each
        # language is then assembled as its parts come in
        words = dictionary(pool, a.seed) if "uk" in langs else []
        extra = {code: talks(pool, code, a.seed) for code in langs}
        if "uk" in langs:
            extra["uk"] = words + extra["uk"]
        names = {code: named(pool, code, a.seed) for code in langs}
        drawn = {code: chunks(pool, code, a.stories, a.max_draws, a.seed) for code in langs}
        # Access is ONE_PASS and always uses seed zero, even when the stories change.
        access = {code: pool.submit(pin, code, 0) for code in langs}
        for code in langs:
            stats["languages"][code] = release(code, a.stories, drawn[code],
                                               extra.get(code, []), names[code], a.seed)
            s = stats["languages"][code]
            s["access_pool"] = access[code].result()
            print(f"{code}: {s['records']:,} records from {s['draws']:,} draws, "
                  f"{total(s, 'chars'):,} chars", flush=True)
    write_metadata(stats)
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
