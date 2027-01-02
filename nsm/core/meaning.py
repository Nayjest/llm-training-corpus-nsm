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

in each of the language's ways to ask it (`define`), and the other
way round, once:

    > An animal of one kind. Animals of this kind … Which word means this?
    < Bird.

A card that names a thing or a person is asked as a chat asks it too,
with the language's own phrase for it (`what`, `who`, and its `form`
where the wording agrees with it: «Хто така мати?»):

    > What is a bird?                     > Хто такий лікар?
    < An animal of one kind. …            < Хтось. Ця людина знає багато …

A word the stories say for the card besides its own (`also`: "Mom"
for "mother", «doctor» for «médico») is asked too, and answered with
the card's word and its definition:

    > What does “Mom” mean?
    < Mother. A woman. Before someone lived, this someone was inside …

A card said better once higher cards are known has deeper definitions
(`deeper:` after the card): each comes at the level of the highest card
it names, after the card's own, and is asked with the words it uses:

    > Explain “surprised” with the word “to expect”.
    < Something happened suddenly. Before, someone expected something else. …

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
from nsm.core import draws, yamlio
from nsm.core.realize import Language

LANGS = Path(__file__).resolve().parent.parent / "langs"
BRACE = re.compile(r"\{([^{}]+)\}")
OPENING = "“«„"
CLOSING = "”»"
SHAPES = ("define", "name")
NOUNS = ("what", "who")           # a card that names a thing, or a person, asked as such
VIA = 2                           # the words a deeper definition is asked with, at most


@dataclass(frozen=True, slots=True)
class Entry:
    id: str                       # the card
    word: str                     # what the language calls it, as quoted
    lines: tuple[str, ...]        # the explication in this language, braces kept
    level: float
    also: tuple[str, ...] = ()    # what the stories call it besides: "Mom"
    rank: int = 0                 # its order within the level: after what it names
    via: tuple[str, ...] = ()     # a deeper definition: the words it is asked with
    index: int = 0                # 0 the card's own definition, 1… its deeper ones
    what: str = ""                # a thing, as «Що таке {what}?» says it: "a bird"
    who: str = ""                 # a person, as «Хто такий {who}?» says it: "a doctor"
    form: str = ""                # which wording agrees with it: «f» for «Хто така…»
    about: str = ""               # as the `about` records ask of it: «Розкажи про котів.»


@cache
def concepts() -> Concepts:
    return Concepts.load()


@cache
def source(code: str) -> list[dict]:
    """The language's definitions file, read once: the words it may use
    (`prime`, `function` records) and one record per card (`id`)."""
    path = LANGS / code / "definitions.yaml"
    found = yamlio.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    # the book senses (nsm/lexicon/senses.py): their definitions are made, not written
    from nsm.lexicon import senses
    return found + list(senses.definitions(code))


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
                           tuple(r.get("also", ())), c.depth.get(card.id, 0),
                           what=r.get("what", ""), who=r.get("who", ""), form=r.get("form", ""),
                           about=r.get("about", "")))
    return tuple(sorted(found, key=lambda e: (e.level, e.rank, e.id)))


def deeper_lines(code: str) -> dict[str, list[tuple[str, ...]]]:
    """A language's deeper definitions, card by card, in the order of the
    card's `deeper` records; English says the cards' own lines."""
    c = concepts()
    if code == "en":
        return {cid: [d.explication for d in ds] for cid, ds in c.deeper.items()}
    found: dict[str, list[tuple[str, ...]]] = {}
    for r in source(code):
        if "deeper" in r:
            found.setdefault(str(r["deeper"]), []).append(tuple(r.get("lines") or ()))
    return found


def via(code: str, needs: tuple[str, ...], known: tuple[str, ...] = ()) -> tuple[str, ...]:
    """The words a deeper definition is asked with: of the cards it names
    that the card's own definition does not (`known`), the highest, at
    most VIA, in the order the definition names them."""
    c = concepts()
    words = {e.id: e.word for e in entries(code)}
    new = [n for n in needs if n not in known] or list(needs)
    top = sorted(new, key=lambda n: -c.levels.get(n, 0))[:VIA]
    return tuple(words[n] for n in needs if n in top and n in words)


@cache
def deeper_entries(code: str) -> tuple[Entry, ...]:
    """Every deeper definition the language says, from the lowest level up."""
    c = concepts()
    base = {e.id: e for e in entries(code)}
    lines = deeper_lines(code)
    found = []
    for cid, ds in c.deeper.items():
        if cid not in base:
            continue
        for i, (d, said) in enumerate(zip(ds, lines.get(cid, [])), 1):
            found.append(Entry(cid, base[cid].word, said, c.deeper_level(d), (),
                               c.deeper_depth(d), via(code, d.needs, c.cards[cid].needs), i))
    return tuple(sorted(found, key=lambda e: (e.level, e.rank, e.id, e.index)))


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
    return re.sub(rf"([{OPENING}]\s*)(\w)", capital, text)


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
    return frames[zlib.crc32(draws.key(f"{key}:{shape}").encode("utf-8")) % len(frames)]


def frames(lang: Language, shape: str, form: str = "") -> list[str]:
    """Every way the language asks a shape; for `what` and `who`, the
    ways that agree with a `form`, the plain ones («m») by default."""
    found = lang.meaning[shape]
    if isinstance(found, dict):
        found = found[form or "m"]
    return [found] if isinstance(found, str) else list(found)


def noun_frame(lang: Language, entry: Entry) -> str:
    """How a card that names a thing or a person is asked as such, the
    same wording for it every time."""
    shape = "who" if entry.who else "what"
    found = frames(lang, shape, entry.form)
    said = found[zlib.crc32(draws.key(f"{entry.id}:{shape}").encode("utf-8")) % len(found)]
    said = said.format(**{shape: entry.who or entry.what})
    # the euphony the answer gets too, where the language asks for it
    # (`meaning.euphony`): «Qu'est-ce qu'un abri ?»
    return lang.fill(said) if lang.meaning.get("euphony") else said


def deeper_frame(lang: Language, entry: Entry) -> str:
    """How a deeper definition is asked: the card's word, and the words it
    is said with."""
    shape = "deeper" if len(entry.via) == 1 else "deeper2"
    key = f"{entry.id}:{entry.index}"
    return frame(lang, shape, key).format(word=entry.word, a=entry.via[0], b=entry.via[-1])


def render(lang: Language, entry: Entry, shape: str, word: str = "", n: int = -1) -> str:
    """The card's word asked, or its definition: in the `n`th wording of
    `define`, or one drawn; as a thing or a person (`what`); `word`, one
    of its `also`, asked and answered with the card's word first; a
    deeper definition asked with the words it uses."""
    text = sentences(lang, entry.lines)
    if shape == "deeper":
        return f"> {deeper_frame(lang, entry)}\n< {text}"
    if shape == "what":
        return f"> {noun_frame(lang, entry)}\n< {text}"
    if shape == "define" and n >= 0:
        return f"> {frames(lang, 'define')[n].format(word=entry.word)}\n< {text}"
    if word:
        return (f"> {frame(lang, 'define', word).format(word=word)}\n"
                f"< {upper_first(entry.word)}. {text}")
    if shape == "define":
        return f"> {frame(lang, shape, entry.id).format(word=entry.word)}\n< {text}"
    return f"> {text} {frame(lang, shape, entry.id)}\n< {upper_first(entry.word)}."


def records(lang: Language) -> list[tuple[Entry, str, str]]:
    """Every card the language defines asked in each wording of
    `define`, named back once, asked as a thing or a person where it is
    one, and one record for each word of its `also`, lowest level first:
    the card, the word the record is about, the text."""
    found: list[tuple[Entry, str, str]] = []
    for e in entries(lang.code):
        found += [(e, e.word, render(lang, e, "define", n=n))
                  for n in range(len(frames(lang, "define")))]
        found.append((e, e.word, render(lang, e, "name")))
        if e.what or e.who:
            found.append((e, e.word, render(lang, e, "what")))
        found += [(e, word, render(lang, e, "define", word)) for word in e.also]
    for e in deeper_entries(lang.code):
        found += [(e, e.word, render(lang, e, shape)) for shape in ("deeper", "name")]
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
    # a book sense a language has no word for is left out of it, not missing
    # (nsm/lexicon/senses.py; `python -m nsm.lexicon.senses --check`)
    from nsm.lexicon import senses
    found += [f"{code}: no definition of {card.id}" for card in c.cards.values()
              if card.explication and card.id not in said and card.id not in senses.network()]
    found += [f"{code}: {i} is no explicated card" for i in sorted(said)
              if i not in c.cards or not c.cards[i].explication]
    seen: dict[str, str] = {}
    lang = Language.load(code)
    texts: dict[str, str] = {}
    nouns: dict[str, str] = {}               # a phrase of `what` or `who` → its card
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
        for shape in NOUNS:
            if phrase := getattr(e, shape):
                if phrase in nouns:
                    found.append(f"{code}: «{phrase}» asks of {nouns[phrase]} and {e.id}")
                nouns[phrase] = e.id
                said = lang.meaning.get(shape)
                if isinstance(said, dict) and (e.form or "m") not in said:
                    found.append(f"{code}: {e.id}: no wording of `{shape}` agrees with «{e.form}»")
        if e.what and e.who:
            found.append(f"{code}: {e.id} is asked both as a thing and as a person")
        text = sentences(lang, e.lines)
        if text in texts:
            found.append(f"{code}: {e.id} reads like {texts[text]}")
        texts[text] = e.id
    return found + deeper_problems(code, texts) + unnamed(code)


def deeper_problems(code: str, texts: dict[str, str]) -> list[str]:
    """A language's deeper definitions against the cards': as many for
    each card, line for line, the same cards on each line, the language's
    NSM, and none that reads like another definition."""
    c = concepts()
    lang = Language.load(code)
    found: list[str] = []
    lines = deeper_lines(code)
    for cid in sorted(set(lines) - set(c.deeper)):
        found.append(f"{code}: deeper {cid}: the card has no deeper explication")
    for cid, ds in c.deeper.items():
        said = lines.get(cid, [])
        if len(said) != len(ds):
            found.append(f"{code}: deeper {cid}: {len(said)} definitions, the card {len(ds)}")
        for d, mine in zip(ds, said):
            if len(mine) != len(d.explication):
                found.append(f"{code}: deeper {cid} has {len(mine)} lines, the card "
                             f"{len(d.explication)}")
            for line, english in zip(mine, d.explication):
                if sorted(molecules(line)) != sorted(molecules(english)):
                    found.append(f"{code}: deeper {cid}: «{line}» names {molecules(line)}, "
                                 f"the card {molecules(english)}")
                if code != "en" and (bad := outside(code, line)):
                    found.append(f"{code}: deeper {cid}: not the language's NSM: "
                                 f"{', '.join(bad)} — «{line}»")
                if line.count("{") != line.count("}"):
                    found.append(f"{code}: deeper {cid}: unbalanced braces — «{line}»")
                if "_" in plain(line):
                    found.append(f"{code}: deeper {cid}: a card id said as a word — «{line}»")
            if mine and mine[-1].endswith(":"):
                found.append(f"{code}: deeper {cid}: the last line runs on into nothing")
            text = sentences(lang, mine)
            if text in texts:
                found.append(f"{code}: deeper {cid} reads like {texts[text]}")
            texts[text] = f"deeper {cid}"
    for e in deeper_entries(code):
        if not e.via:
            found.append(f"{code}: deeper {e.id}: names no card the language defines")
    return found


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
        # an elided article: «l'instituteur»
        bare = re.sub(r"^[a-z]+['’](?=\w)", "", bare) if bare[:1].islower() else bare
        if role in words and bare.lower() not in words[role]:
            found.append(f"{code}: «{name}» ({role}) is neither the word of its card "
                         f"nor one of its `also`")
    return found
