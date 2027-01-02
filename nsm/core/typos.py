"""Typos: one slip in one word of a typed question, and reading it back.

    > яка столиця полщі          (written: «Яка столиця Польщі?»)
    < Варшава.

    > waht is the capital of poland
    < Warsaw.

People type a chat question in lower case and with no final mark
(`realize.casual`); one typed question in five (`SLIP`, D3 of
docs/proposals/chat-gaps.md) also has one slip in one word of its
frame — the words the grammar's wording says, not a name, a number or
a word the answer quotes: two letters next to each other swapped, one
dropped, or one doubled. The answer stays what it was. A word must
have four letters or more to slip, so it stays recognizable.

A story's or a talk's questions are typed so too, one record in four
(`TYPED`): every question of it, the text it asks of as written
(`typed`).

The draw is made from the record itself (`slipped`): whether it slips,
which word and how, so no other draw of the record moves. The
validator reads a slipped question back with `Reader`: it is the one
question the grammar can ask that differs from it in one word, a frame
word, by one slip.
"""

from __future__ import annotations

import re
from functools import cache
from nsm.core import draws

SLIP = 0.2                 # of the typed questions, how many have one slip
TYPED = 0.25               # stories and talks: how often a record's questions are typed
LETTERS = 4                # a word slips only with this many letters or more
WORD = re.compile(r"^[^\W\d_]+(?:['’][^\W\d_]+)*$")
SLOT = re.compile(r"\{[^{}]*\}")


def vocabulary(templates) -> frozenset[str]:
    """The frame words of templates: their words outside the slots, in
    lower case. A string, or lists and dicts of them, as grammars hold
    them."""
    found: set[str] = set()

    def walk(t) -> None:
        if isinstance(t, str):
            found.update(w.lower() for w in re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*", SLOT.sub(" ", t)))
        elif isinstance(t, dict):
            for v in t.values():
                walk(v)
        elif isinstance(t, (list, tuple)):
            for v in t:
                walk(v)
    walk(templates)
    return frozenset(found)


def variants(word: str) -> list[str]:
    """Every slip of a word: two letters next to each other swapped, one
    dropped, one doubled; never the word itself."""
    out = []
    for i in range(len(word) - 1):
        if word[i] != word[i + 1]:
            out.append(word[:i] + word[i + 1] + word[i] + word[i + 2:])
    out += [word[:i] + word[i + 1:] for i in range(1, len(word))]     # the first letter stays
    out += [word[:i + 1] + word[i] + word[i + 1:] for i in range(len(word))]
    return [w for w in dict.fromkeys(out) if w != word]


def is_slip(clean: str, said: str) -> bool:
    return said in variants(clean)


def eligible(text: str, frame: frozenset[str]) -> list[int]:
    """The places of the words that may slip: frame words of LETTERS or
    more, whole words with no mark on them."""
    return [i for i, w in enumerate(text.split(" "))
            if WORD.match(w) and len(w) >= LETTERS and w.lower() in frame]


def slipped(text: str, frame: frozenset[str], key: str, words: frozenset[str] = frozenset(),
            ends: bool = False, euphonic=None) -> str:
    """The typed question as typed: one time in SLIP with one slip in one
    of its frame words, drawn from `key` (the record) alone; never a slip
    that is a word itself (`words`, the language's `lexicon`): "what"
    is not "hat". `ends` — the word keeps its first and last letters,
    where names are put in after the slip: the euphony chooses again
    next to them, and «попросив у Павла» is «попросви в Павла».
    `euphonic` — the language's euphony (`Language._euphonic`): a slip
    that would leave a euphonic question one the euphony changes
    («de ofotball» for «de football») is drawn again among those that do
    not, since the names put in later are fitted only into a euphonic
    line («qu'Émilie», not «que Émilie»)."""
    rng = draws.rng(f"slip:{key}")
    if rng.random() >= SLIP:
        return text
    places = eligible(text, frame)
    if not places:
        return text
    i = rng.choice(places)
    # only a slip of this word alone: «poowiedz» is «powiedz» and «opowiedz» both
    said = text.split(" ")
    clean = [v for v in variants(said[i]) if sources(frame).get(v) == {said[i].lower()}
             and v not in frame and v not in words
             and (not ends or (v[0], v[-1]) == (said[i][0], said[i][-1]))]
    if not clean:
        return text
    chosen = rng.choice(clean)
    if euphonic is not None and euphonic(text) == text:
        def keeps(v: str) -> bool:
            line = " ".join([*said[:i], v, *said[i + 1:]])
            return euphonic(line) == line
        if not keeps(chosen):
            fine = [v for v in clean if keeps(v)]
            if not fine:
                return text
            chosen = fine[rng.randrange(len(fine))]
    said[i] = chosen
    return " ".join(said)


@cache
def sources(frame: frozenset[str]) -> dict[str, set[str]]:
    """Each slip of a frame word, and the frame words it is a slip of."""
    found: dict[str, set[str]] = {}
    for word in frame:
        if len(word) >= LETTERS:
            for v in variants(word):
                found.setdefault(v, set()).add(word)
    return found


class Reader:
    """Typed questions read back: a question the grammar can ask, or one
    that differs from it in one frame word by one slip."""

    def __init__(self, questions, frame: frozenset[str]):
        self.exact = set(questions)
        self.frame = frame
        self.masked: dict[tuple, list[tuple[str, str]]] = {}
        for q in self.exact:
            words = q.split(" ")
            for i in eligible(q, frame):
                key = (len(words), i, tuple(words[:i]), tuple(words[i + 1:]))
                self.masked.setdefault(key, []).append((words[i], q))

    def read(self, text: str) -> str | None:
        """The question as the grammar says it, or None."""
        if text in self.exact:
            return text
        words = text.split(" ")
        found = {q for i in range(len(words))
                 for clean, q in self.masked.get((len(words), i, tuple(words[:i]), tuple(words[i + 1:])), ())
                 if is_slip(clean, words[i])}
        return found.pop() if len(found) == 1 else None


@cache
def lexicon(code: str) -> frozenset[str]:
    """The words the language says anywhere in its grammar and its
    definitions, which no slip may turn a word into."""
    from nsm.core import meaning
    from nsm.core.realize import Language
    import dataclasses
    lang = Language.load(code)
    found = set(vocabulary([getattr(lang, f.name) for f in dataclasses.fields(lang)
                            if isinstance(getattr(lang, f.name), (dict, list, tuple, str))]))
    for e in meaning.entries(code):
        found |= vocabulary([e.word, e.what, e.who, e.about, *e.lines, *e.also])
    return frozenset(found)


def steady(lang, words: frozenset[str]) -> frozenset[str]:
    """The words the language's euphony never changes: «встає» is «устає»
    after a consonant, so a slip in it could not be read back next to
    a name the euphony chose again for."""
    def same(w: str) -> bool:
        # after a word that ends in a vowel and one that ends in a
        # consonant, in either alphabet, and at the start
        return (all(lang.fill(f"{before} {w} та").split(" ")[1] == w
                    for before in ("та", "кіт", "la", "el"))
                and lang.fill(f"{w} та").split(" ")[0] == w)
    return frozenset(w for w in words if same(w))


@cache
def asked(code: str) -> frozenset[str]:
    """The frame words of the questions after a story or a talk, and of
    the request for a story: the words a slip may fall in."""
    from nsm.core.realize import Language
    lang = Language.load(code)
    return steady(lang, vocabulary([lang.questions, lang.forms]))


def typed(lang, text: str, key: str, always: bool = False, slips: bool = True) -> str:
    """A story's or a talk's questions as people type them, one record in
    TYPED drawn from `key` alone: every line the user says («> …») in
    lower case and with no final mark, one in SLIP of them with a slip.
    The text and the answers stay as written. `always` — typed whatever
    the draw; `slips` — with no slips, as the validator reads them back."""
    from nsm.core.realize import casual
    if not always and draws.rng(f"typed:{key}").random() >= TYPED:
        return text
    frame, words = asked(lang.code), lexicon(lang.code)
    lines = text.split("\n")
    for n, line in enumerate(lines):
        if line.startswith("> "):
            said = casual(line[2:])
            lines[n] = "> " + (slipped(said, frame, f"{key}:{n}", words, ends=True, euphonic=lang._euphonic)
                               if slips else said)
    return "\n".join(lines)
