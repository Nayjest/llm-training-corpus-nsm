"""Spelling records: the written form of a word, not its meaning.

    > Продиктуй по літерах прізвище «Ткаченко».   > Напиши ім'я «ярослав» з великої літери.
    < Т-к-а-ч-е-н-к-о.                            < Ярослав.
    > Назви п'яту літеру прізвища «Ткаченко».     > Чи всі літери в імені «Ярослaв» українські?
    < П'ята літера — «е».                         < Ні: шоста літера, «a», латинська.

A word is asked about as it is written, letter by letter: spelled and
built back from its letters (`spell`, `join`), its first and last
letter, the letter at a place, how many letters it has and how many of
one letter (`first`, `last`, `nth`, `length`, `count`); written in
capitals, in small letters or with a capital first (`upper`, `lower`,
`capital`). A letter of one alphabet may look like a letter of another,
Ukrainian «р» like Latin "p", and be another letter: which letter looks
like which (`twin`), whether two are the same letter (`same`), whether a
word has a letter of the other alphabet in it (`mixed`), whether it is
written in ASCII alone (`ascii`). In a language whose letters carry
marks, which letters of a word do (`marked`), and the word without them
(`strip`): Spanish «canción», «cancion».

The words are the language's own: its first names and surnames
(first_names.yaml, surnames.yaml) and the words of its lexicon, the
nouns of the world's objects and the verbs that have an `inf`; only
those of the alphabet's letters (an accented one as the letter `same`
names), so «м'яч» is none. A name is asked about by most operations,
a word of the lexicon by those of `LEXICON`: `lower` («ярослав» is no
way to write a name) and `capital` (a lexicon word has no capital) are
each one kind's own. Of the names, each operation asks the first so many
(`NAMES`) by a hash of the operation and the name: a name more or less
in a list changes a record or two, not every record after it. A held-out
name is asked about too, and its record goes to `probe` like any record
that shows it; but not where the text could hide it, a letter of it
swapped for its twin (`HIDES`).

`ascii` and `marked` draw from the names and the lexicon together, as
many words of one answer as of the other, so that "no" is never the
safe guess. For `ascii` those are the words that can be written in ASCII
alone: as they are, "Bitter", or every letter its twin, «Тарас» as
"Tapac", Latin letters that look Ukrainian. Each is asked twice: so, and
with one letter its look-alike from outside ASCII, "Bіtter", "Tapаc";
then half as many words that have a letter outside ASCII as they are
written, «Поклонська», «Lladó».

The grammar's `spelling` section says it all: the questions and the
answers, what a word is (`what`: «ім'я», «прізвище», «слово», in the
forms the frames take), the places (`ordinals`), the two alphabets
(`scripts`: the language's own and the other one) and `twins`, each
letter of the own alphabet that looks like a letter of the other, and
`plain`, a marked letter without its mark, where the language has them.
An operation the section has no question for is not asked: Ukrainian
and English have no `plain`. The places go as far as `ordinals` does: a
letter past them is not asked about.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from nsm.core import names as naming
from nsm.core import words
from nsm.core.realize import Language, capitalized, listed

OPERATIONS = ("spell", "join", "first", "last", "nth", "length", "count",
              "upper", "lower", "capital", "twin", "same", "mixed", "ascii", "marked", "strip")
# how many names each operation asks about, at most
NAMES = {"spell": 250, "join": 250, "first": 100, "last": 100, "nth": 200, "length": 150,
         "count": 150, "upper": 100, "capital": 150, "mixed": 150, "ascii": 150,
         "marked": 150, "strip": 150}
# the operations asked of every word of the lexicon, besides the names
LEXICON = ("upper", "lower", "mixed", "strip")
# the operations that draw from the names and the lexicon together, by
# answer: as many words of one answer as of the other
POOLED = ("ascii", "marked")
# the operations whose text may not show the word as it is written: a
# held-out name is not asked about there
HIDES = frozenset({"mixed", "ascii"})
# the answer is the word itself, written as it is: never capitalized
VERBATIM = frozenset({"spell", "join", "upper", "lower", "capital", "strip"})
WHATS = ("first", "surname", "word")
SLOT = re.compile(r"\{(\w+):(\w+)\}")


@dataclass(frozen=True, slots=True)
class Record:
    op: str
    word: str = ""        # as the question writes it, a twin perhaps swapped in
    what: str = "word"    # first, surname or word: what the word is
    key: str = ""         # a word of the lexicon: its object or verb
    n: int = 0            # nth: the place asked about, from 1
    letter: str = ""      # count: the letter counted; twin and same: the first letter
    other: str = ""       # same: the second letter
    own: bool = True      # twin: `letter` is of the language's own alphabet

    @property
    def draw(self) -> str:
        """Its place in a release: what it asks, not its number in the list."""
        return f"spelling:{self.op}:{self.word}:{self.n}:{self.letter}:{self.other}"


def made() -> list[Record]:
    """What the records say, apart from their words: an operation and
    the kind of word it asks about. Every one the records ask."""
    named = [Record(op, what=what) for op in NAMES for what in ("first", "surname")]
    return named + [Record(op) for op in LEXICON + POOLED] + [Record("twin"), Record("same")]


# --- the words ---------------------------------------------------------------

def spelt(lang: Language, word: str) -> bool:
    """A word of the alphabet's letters, two at least: one to spell."""
    said = lang.words
    abc, same = said["alphabet"], said.get("same", {})
    return len(word) > 1 and all(same.get(c, c) in abc for c in word.lower())


def names(lang: Language) -> dict[str, str]:
    """Every first name and surname of the alphabet's letters, and what
    it is: a first name where it is both."""
    found: dict[str, str] = {}
    for g in ("m", "f"):
        for entry in lang.first_names.get(g, ()):
            found.setdefault(entry["name"], "first")
    for family in lang.surnames:
        for g in ("m", "f"):
            found.setdefault(family[g]["name"], "surname")
    return {w: what for w, what in found.items() if spelt(lang, w)}


def lexicon(lang: Language) -> dict[str, str]:
    """The nouns of the world's objects and the verbs that have an `inf`,
    each by its object or verb."""
    found = {w["nom"]: key for key, w in lang.objects.items()}
    for key, forms in lang.verbs.items():
        if "inf" in forms:
            found.setdefault(forms["inf"], key)
    return {w: key for w, key in found.items() if spelt(lang, w) and w == w.lower()}


def _hash(*parts: str) -> bytes:
    return hashlib.blake2b(":".join(parts).encode("utf-8"), digest_size=8).digest()


def first_of(words: list, op: str, k: int) -> list:
    """The first `k` of the words by a hash of the operation and the word;
    a word may come as a tuple that starts with it."""
    def word(w) -> str:
        return w if isinstance(w, str) else w[0]
    return sorted(words, key=lambda w: _hash("spelling", op, word(w)))[:k]


# --- the alphabets -----------------------------------------------------------

def twins(lang: Language) -> dict[str, str]:
    """Each letter of the own alphabet that looks like one of the other."""
    return lang.spelling.get("twins", {})


def places(lang: Language) -> int:
    """How far the places go: as many as `ordinals` names."""
    return len(lang.spelling["ordinals"]["nom"])


def swapped(lang: Language, word: str, salt: str, every: bool = False) -> str:
    """The word with one letter that has a twin written as its twin, the
    letter by a hash; with `every`, every letter. The word itself where
    no letter (or not every letter) has one within the places asked."""
    pairs = twins(lang)
    if every:
        return "".join(pairs[c] for c in word) if all(c in pairs for c in word) else word
    at = [i for i, c in enumerate(word[:places(lang)]) if c in pairs]
    if not at:
        return word
    i = at[int.from_bytes(_hash("swap", salt, word), "big") % len(at)]
    return word[:i] + pairs[word[i]] + word[i + 1:]


def foreign(lang: Language, word: str) -> int:
    """The place, from 1, of the first letter of the other alphabet in
    the word; 0 where there is none."""
    others = set(twins(lang).values())
    return next((i + 1 for i, c in enumerate(word) if c in others), 0)


def in_ascii(lang: Language, word: str) -> str:
    """The word written in ASCII alone: as it is, or every letter its
    twin («Тарас» as "Tapac"); "" where it cannot be."""
    if word.isascii():
        return word
    every = swapped(lang, word, "", every=True)
    return every if every.isascii() else ""


def off_ascii(lang: Language, word: str) -> str:
    """A word in ASCII with one letter, by a hash, its look-alike from
    outside ASCII: "Bitter" as "Bіtter", "Tapac" as "Tapаc". The word
    itself where no letter within the places has one."""
    looks = {a: b for pair in twins(lang).items() for a, b in (pair, pair[::-1])
             if a.isascii() and not b.isascii()}
    at = [i for i, c in enumerate(word[:places(lang)]) if c in looks]
    if not at:
        return word
    i = at[int.from_bytes(_hash("off", word), "big") % len(at)]
    return word[:i] + looks[word[i]] + word[i + 1:]


def outside_ascii(word: str) -> int:
    """The place, from 1, of the first character outside ASCII; 0 if none."""
    return next((i + 1 for i, c in enumerate(word) if ord(c) > 127), 0)


def marked(lang: Language, word: str) -> list[str]:
    """The word's letters that carry a mark, each once, in order."""
    plain = lang.spelling.get("plain", {})
    return list(dict.fromkeys(c for c in word if c.lower() in plain))


def stripped(lang: Language, word: str) -> str:
    """The word with every mark taken off: «Wójcik» → «Wojcik»."""
    plain = lang.spelling.get("plain", {})

    def bare(c: str) -> str:
        p = plain.get(c.lower(), c.lower())
        return p.upper() if c.isupper() else p if c.lower() in plain else c
    return "".join(map(bare, word))


# --- the records -------------------------------------------------------------

def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in asked(lang)]


def asked(lang: Language) -> list[Record]:
    """Every record the language asks, by operation."""
    said = lang.spelling
    people, words_of = names(lang), lexicon(lang)
    held = naming.held_forms(lang)
    found: list[Record] = []
    for op in OPERATIONS:
        if op not in said or op in ("marked", "strip") and not said.get("plain"):
            continue
        if op in ("twin", "same"):
            found += _letters(lang, op)
            continue
        pool = [(w, what, "") for w, what in people.items()
                if _fits(lang, op, w) and not (op in HIDES and w in held)]
        lexical = [(w, "word", key) for w, key in words_of.items() if _fits(lang, op, w)]
        if op in POOLED:
            found += _pooled(lang, op, pool + lexical)
            continue
        chosen = first_of(pool, op, NAMES.get(op, 0)) + (lexical if op in LEXICON else [])
        found += [_record(lang, op, w, what, key) for w, what, key in chosen]
    return found


def _pooled(lang: Language, op: str, pool: list[tuple[str, str, str]]) -> list[Record]:
    """`ascii`: half the words that can be written in ASCII, each so and
    with one letter off it, and a quarter that cannot, as they are.
    `marked`: half with a marked letter, half without."""
    k = NAMES[op]
    if op == "marked":
        yes = [x for x in pool if marked(lang, x[0])]
        no = [x for x in pool if not marked(lang, x[0])]
        return [Record(op, w, what, key)
                for w, what, key in first_of(yes, op, k // 2) + first_of(no, op, k // 2)]
    found = []
    for w, what, key in first_of([x for x in pool if in_ascii(lang, x[0])], op, k // 2):
        plain = in_ascii(lang, w)
        found += [Record(op, form, what, key) for form in dict.fromkeys((plain, off_ascii(lang, plain)))]
    rest = first_of([x for x in pool if not in_ascii(lang, x[0])], op, k // 4)
    return found + [Record(op, w, what, key) for w, what, key in rest]


def _fits(lang: Language, op: str, word: str) -> bool:
    """Whether an operation can ask about the word."""
    if op == "capital":                 # a name written in small letters
        return word[0].isupper() and word[1:] == word[1:].lower()
    if op == "mixed":                   # one letter of it may be swapped
        return any(c in twins(lang) for c in word[:places(lang)])
    if op == "strip":
        return bool(marked(lang, word))
    if op in ("nth", "count"):
        return len(word) > 2
    return True


def _record(lang: Language, op: str, word: str, what: str, key: str) -> Record:
    """The record of an operation about a word, with what it draws by a
    hash of the word: the place, the letter, a twin swapped in."""
    h = int.from_bytes(_hash("draw", op, word), "big")
    if op == "nth":
        return Record(op, word, what, key, n=1 + h % min(len(word), places(lang)))
    if op == "count":                   # every other word, a letter it has twice or more
        letters = list(dict.fromkeys(word.lower()))
        twice = [c for c in letters if word.lower().count(c) > 1]
        among = twice if twice and h % 2 else letters
        return Record(op, word, what, key, letter=among[h // 2 % len(among)])
    if op == "capital":
        return Record(op, word.lower(), what, key)
    if op == "upper":
        return Record(op, word, what, key)
    if op == "lower":
        return Record(op, word.upper(), what, key)
    if op == "mixed":                   # as it is, or with one twin
        return Record(op, swapped(lang, word, op) if h % 2 else word, what, key)
    return Record(op, word, what, key)


def _letters(lang: Language, op: str) -> list[Record]:
    """`twin`: each pair asked both ways. `same`: each pair twice, once
    as two letters of one alphabet and once as a letter and its twin,
    which alphabet first and which letter first by a hash."""
    found = []
    for a, b in twins(lang).items():
        if op == "twin":
            found += [Record(op, letter=a, own=True), Record(op, letter=b, own=False)]
            continue
        h = int.from_bytes(_hash("same", a, b), "big")
        one = (a, a) if h % 2 else (b, b)
        two = (a, b) if h // 2 % 2 else (b, a)
        found += [Record(op, letter=x, other=y) for x, y in (one, two)]
    return found


# --- the text ----------------------------------------------------------------

def spell(word: str) -> str:
    """«Т-к-а-ч-е-н-к-о»: each letter as it is written, joined by hyphens."""
    return "-".join(word)


def ordinal(lang: Language, n: int, case: str) -> str:
    return lang.spelling["ordinals"][case][n - 1]


def counted(lang: Language, n: int) -> str:
    """How many letters: «дві», "twice", by `count_is` where the language
    has its own words for it, the numeral in the gender of a letter else."""
    own = lang.spelling.get("count_is", {})
    frame = own.get(str(n), own.get("n", "{n}"))
    return frame.replace("{n}", words.count(lang, n))


def script(lang: Language, letter: str) -> str:
    """«own» for a letter of the language's alphabet, «other» for a twin."""
    return "other" if letter in set(twins(lang).values()) else "own"


def render(lang: Language, r: Record) -> str:
    """The question and its answer, as two marked lines."""
    said = lang.spelling
    scripts = said["scripts"]
    slots = {"word": r.word, "letter": r.letter}

    def filled(frame: str, **more: str) -> str:
        values = {**slots, **more}

        def case(m: re.Match) -> str:
            name, form = m.groups()
            if name == "what":
                return said["what"][r.what][form]
            if name == "nth":
                return ordinal(lang, int(values["nth"]), form)
            return scripts[values[name]][form]
        text = SLOT.sub(case, frame)
        for name, value in values.items():
            text = text.replace("{" + name + "}", value)
        return text

    op, word = r.op, r.word
    if op == "spell":
        question, answer = filled(said[op]), spell(word)
    elif op == "join":
        question, answer = filled(said[op], letters=spell(word)), word
    elif op in ("first", "last"):
        letter = word[0] if op == "first" else word[-1]
        question, answer = filled(said[op]), filled(said[op + "_is"], letter=letter)
    elif op == "nth":
        question = filled(said[op], nth=str(r.n))
        answer = filled(said["nth_is"], nth=str(r.n), letter=word[r.n - 1])
    elif op == "length":
        question, answer = filled(said[op]), words.count(lang, len(word))
    elif op == "count":
        question = filled(said[op])
        answer = counted(lang, sum(c.lower() == r.letter for c in word))
    elif op in ("upper", "lower", "capital", "strip"):
        question = filled(said[op])
        answer = (word.upper() if op == "upper" else word.lower() if op == "lower"
                  else capitalized(word) if op == "capital" else stripped(lang, word))
    elif op == "twin":
        a, b = ("own", "other") if r.own else ("other", "own")
        pairs = twins(lang) if r.own else {v: k for k, v in twins(lang).items()}
        question = filled(said[op], a=a, b=b)
        answer = filled(said["twin_is"], b=b, letter=pairs[r.letter])
    elif op == "same":
        a, b = script(lang, r.letter), script(lang, r.other)
        question = filled(said[op], a=r.letter, b=r.other)
        answer = (filled(said["same_yes"], s=a) if r.letter == r.other else
                  filled(said["same_no"], a=r.letter, b=r.other, sa=a, sb=b))
    elif op in ("mixed", "ascii"):
        at = foreign(lang, word) if op == "mixed" else outside_ascii(word)
        question = filled(said[op], own="own")
        answer = (lang.answers["yes"].rstrip(".") if not at else
                  filled(said[op + "_no"], nth=str(at), letter=word[at - 1], other="other"))
    else:                                       # marked
        letters = marked(lang, word)
        question = filled(said[op])
        answer = (listed([filled(said["item"], letter=c) for c in letters], said["and"])
                  if letters else said["none"])
    question = capitalized(lang.fill(question))
    answer = answer if op in VERBATIM else capitalized(lang.fill(answer))
    return f"> {question}\n< {answer}."
