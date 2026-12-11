"""Meaning records: what the word of a concept card means, in every language.

A concept card (`nsm/concepts/<area>.yaml`) explicates its concept in
NSM English, through the primes and, in braces, the cards of lower
levels. A language says the same lines in its own words
(`langs/<code>/definitions.yaml`): its exponents of the primes, the
braces kept, one line for each line of the card. So a definition in any
language names only concepts no higher than its own level, and the
record carries that level as its layer; within a level the definitions
come in the order of their depth, so a molecule's comes before the
definitions that name it. English says the card's lines as they are.

    > What does “bird” mean?
    < An animal of one kind. Animals of this kind can move above the
      ground, in the sky.

and the other way round:

    > An animal of one kind. Animals of this kind … Which word means this?
    < Bird.

A word the stories say for the card besides its own (`also`: "Mom"
for "mother", «doctor» for «médico») is asked too, and answered with
the card's word and its definition:

    > What does “Mom” mean?
    < Mother. A woman. Before someone lived, this someone was inside …

A line that ends with «:» runs on into the next one; words in quotes are
what someone says or thinks, and start with a capital letter.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from nsm.concepts import Concepts
from nsm.core import yamlio
from nsm.core.realize import Language

LANGS = Path(__file__).resolve().parent.parent / "langs"
BRACE = re.compile(r"\{([^{}]+)\}")
OPENING = "“«„"
CLOSING = "”»"
SHAPES = ("define", "name")


@dataclass(frozen=True, slots=True)
class Entry:
    id: str                       # the card
    word: str                     # what the language calls it, as quoted
    lines: tuple[str, ...]        # the explication in this language, braces kept
    level: float
    also: tuple[str, ...] = ()    # what the stories call it besides: "Mom"


@cache
def concepts() -> Concepts:
    return Concepts.load()


@cache
def source(code: str) -> list[dict]:
    """The language's definitions file, read once: the words it may use
    (`prime`, `function` records) and one record per card (`id`)."""
    path = LANGS / code / "definitions.yaml"
    return yamlio.loads(path.read_text(encoding="utf-8")) if path.exists() else []


@cache
def entries(code: str) -> tuple[Entry, ...]:
    """Every card the language defines, from the lowest level up. English
    takes the lines of the card itself."""
    c = concepts()
    found = []
    for r in source(code):
        if "id" not in r or r["id"] not in c.cards:
            continue
        card = c.cards[r["id"]]
        lines = tuple(r.get("lines") or (card.explication if code == "en" else ()))
        found.append(Entry(card.id, r["word"], lines, c.levels.get(card.id, 0),
                           tuple(r.get("also", ()))))
    return tuple(sorted(found, key=lambda e: (e.level, c.depth.get(e.id, 0), e.id)))


def plain(line: str) -> str:
    """Braces off: «{animals:animal}» says «animals», «{animal}» «animal»."""
    return BRACE.sub(lambda m: m.group(1).split(":")[0], line)


def molecules(line: str) -> list[str]:
    """The card ids a line names in braces, in order."""
    return [m.split(":")[-1].strip() for m in BRACE.findall(line)]


def upper_first(text: str) -> str:
    """A capital at the start, past an opening quote: «“i see…» → «“I see…»."""
    i = next((i for i, ch in enumerate(text) if ch not in OPENING), len(text))
    return text[:i] + text[i:i + 1].upper() + text[i + 1:]


@cache
def mentions(code: str) -> frozenset[str]:
    """The language's exponents of WORDS: a quote right after one of them
    names a word («the word “like”»), it is no speech."""
    records = (yamlio.loads((LANGS.parent / "concepts" / "english.yaml").read_text(encoding="utf-8"))
               if code == "en" else source(code))
    return frozenset(w.lower() for r in records if r.get("prime") == "WORDS"
                     for w in r.get("words", []))


def speech(text: str, named: frozenset[str] = frozenset()) -> str:
    """Words said or thought start a sentence of their own: a capital
    after every opening quote, but for a word named after one of `named`
    («the word “like”»)."""
    def capital(m: re.Match) -> str:
        before = text[:m.start()].split()
        if before and before[-1].lower() in named:
            return m.group(0)
        return m.group(1) + m.group(2).upper()
    return re.sub(rf"([{OPENING}])(\w)", capital, text)


def stopped(lang: Language, text: str) -> str:
    """A full stop at the end: inside a closing quote in English, after it
    where the language puts it there (`meaning.outside`)."""
    if text[-1:] in CLOSING and not lang.meaning.get("outside"):
        return text[:-1] + "." + text[-1]
    return text + "."


def sentences(lang: Language, lines: tuple[str, ...]) -> str:
    """The explication as running text, one sentence a line; a line that
    ends with «:» goes on into the next one."""
    parts: list[str] = []
    for line in lines:
        text = speech(plain(line), mentions(lang.code))
        if parts and parts[-1].endswith(":"):
            parts[-1] += " " + text
        else:
            parts.append(text)
    # the euphony the other records get: «у небі вночі», "del agua"
    return lang.fill(" ".join(stopped(lang, upper_first(p)) for p in parts))


def frame(lang: Language, shape: str, key: str) -> str:
    """One of the language's ways to ask, the same for a card (`key`, its
    id or a word of its `also`) every time."""
    frames = lang.meaning[shape]
    frames = [frames] if isinstance(frames, str) else frames
    return frames[zlib.crc32(f"{key}:{shape}".encode("utf-8")) % len(frames)]


def render(lang: Language, entry: Entry, shape: str, word: str = "") -> str:
    """The card's word asked, or its definition; `word`, one of its
    `also`, asked and answered with the card's word first."""
    text = sentences(lang, entry.lines)
    if word:
        return (f"> {frame(lang, 'define', word).format(word=word)}\n"
                f"< {upper_first(entry.word)}. {text}")
    if shape == "define":
        return f"> {frame(lang, shape, entry.id).format(word=entry.word)}\n< {text}"
    return f"> {text} {frame(lang, shape, entry.id)}\n< {upper_first(entry.word)}."


def records(lang: Language) -> list[tuple[Entry, str, str]]:
    """Both records of every card the language defines and one for each
    word of its `also`, lowest level first: the card, the word the record
    is about, the text."""
    found: list[tuple[Entry, str, str]] = []
    for e in entries(lang.code):
        found += [(e, e.word, render(lang, e, shape)) for shape in SHAPES]
        found += [(e, word, render(lang, e, "define", word)) for word in e.also]
    return found


# --- checks of the sources (nsm.audit) -----------------------------------

WORD = re.compile(r"\w+(?:['’]\w+)*")


def vocabulary(code: str) -> tuple[frozenset[str], tuple[str, ...]]:
    """The words a definition may say outside braces: the language's
    exponents of the primes and its function words; and the phrases,
    longest first, that are exponents only as a whole."""
    words: set[str] = set()
    phrases: set[str] = set()
    for r in source(code):
        if "function" in r:
            words.update(w.lower() for w in r["function"])
        elif "prime" in r:
            words.update(w.lower() for w in r.get("words", []))
            phrases.update(p.lower() for p in r.get("phrases", []))
    return frozenset(words), tuple(sorted(phrases, key=len, reverse=True))


def outside(code: str, line: str) -> list[str]:
    """Words of a line that are neither exponents, function words nor
    molecules in braces."""
    words, phrases = vocabulary(code)
    text = " " + BRACE.sub(" ", line.lower()) + " "
    for phrase in phrases:
        text = re.sub(rf"(?<!\w){re.escape(phrase)}(?!\w)", " ", text)
    return [w for w in WORD.findall(text) if w not in words]


def problems(code: str) -> list[str]:
    """What is wrong with a language's definitions: a card left out or
    unknown, a word twice (one of an `also` too), a line more or less
    than the card has, a molecule other than the card's on the same
    line, a word that is not the language's NSM, a card's id said as a
    word, a definition that reads like another's, or a word the stories
    call someone by that no definition explains."""
    c = concepts()
    found: list[str] = []
    said = {r["id"] for r in source(code) if "id" in r}
    found += [f"{code}: no definition of {card.id}" for card in c.cards.values()
              if card.explication and card.id not in said]
    found += [f"{code}: {i} is no explicated card" for i in sorted(said)
              if i not in c.cards or not c.cards[i].explication]
    seen: dict[str, str] = {}
    lang = Language.load(code)
    texts: dict[str, str] = {}
    for e in entries(code):
        card = c.cards[e.id]
        # «місяць» is a month, «Місяць» the Moon: the word as quoted
        for word in (e.word, *e.also):
            if word in seen:
                found.append(f"{code}: «{word}» names {seen[word]} and {e.id}")
            seen[word] = e.id
        if len(e.lines) != len(card.explication):
            found.append(f"{code}: {e.id} has {len(e.lines)} lines, the card "
                         f"{len(card.explication)}")
        for mine, english in zip(e.lines, card.explication):
            if sorted(molecules(mine)) != sorted(molecules(english)):
                found.append(f"{code}: {e.id}: «{mine}» names {molecules(mine)}, "
                             f"the card {molecules(english)}")
            for m in molecules(mine):
                if c.levels.get(m, 99) > e.level:
                    found.append(f"{code}: {e.id} (level {e.level}) names {m} "
                                 f"(level {c.levels.get(m)})")
            if code != "en" and (bad := outside(code, mine)):
                found.append(f"{code}: {e.id}: not the language's NSM: "
                             f"{', '.join(bad)} — «{mine}»")
            if mine.count("{") != mine.count("}"):
                found.append(f"{code}: {e.id}: unbalanced braces — «{mine}»")
            if "_" in plain(mine):         # «{right_angle}» says the id
                found.append(f"{code}: {e.id}: a card id said as a word — «{mine}»")
        if e.lines and e.lines[-1].endswith(":"):
            found.append(f"{code}: {e.id}: the last line runs on into nothing")
        text = sentences(lang, e.lines)
        if text in texts:
            found.append(f"{code}: {e.id} reads like {texts[text]}")
        texts[text] = e.id
    return found + unnamed(code)


def unnamed(code: str) -> list[str]:
    """The family and the people at work are called by a word, as by a
    name («Mom», «la doctora», `langs/<code>/names.yaml`): that word,
    its article off, is its card's word or one of its `also`, so the
    word the stories say is the one a definition explains."""
    path = LANGS / code / "names.yaml"
    names = yamlio.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    words = {e.id: {w.lower() for w in (e.word, *e.also)} for e in entries(code)}
    found = []
    for n in names:
        role, name = n.get("role"), n["name"]
        bare = name.split(" ", 1)[1] if " " in name and name[:1].islower() else name
        if role in words and bare.lower() not in words[role]:
            found.append(f"{code}: «{name}» ({role}) is neither the word of its card "
                         f"nor one of its `also`")
    return found
