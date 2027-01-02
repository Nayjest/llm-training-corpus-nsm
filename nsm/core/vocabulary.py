"""Vocabulary records: a book word in a sentence, and a question it answers.

    Сокири роблять із металу.               Whales live in the sea.
    > З чого роблять сокири?                > Where do whales live?
    < З металу.                             < In the sea.

    Кит — це велика тварина.
    > Кит — це тварина чи риба?
    < Тварина.

Each sense of the book vocabulary (`nsm/lexicon/senses.yaml`) that the
network says by its genus and relations, not in lines of NSM, gives one
record for its genus and one for each relation: the fact in a plain
sentence of the grammar's `vocabulary` section, asked about, and answered
in the form the question takes. So a word the definitions say once in its
dictionary form is said here in the plural and in the cases its relations
ask: «у морі», «із металу», «сокирою». A place is where people do what
its `for` says, not a tool they do it with: «У сараї можна щось
запасати», not «Сараєм» (`PLACES`, the variant `place_kind`); a word that
says where one of it is in a way of its own gives it in its source record
(`at`: «на кухні», «по мосту», "auf einem Markt"; the variant `at_form`).
An adjective that says a very great degree or the opposite of another is
asked for by it.

And each sense is asked for its forms, in the order a grammar gives them:
«Як відмінюється слово «сокира»?» — «Сокира, сокири, сокирі, …», a verb's
persons, an adjective's genders, as many as the language's data holds.

A language's own word that means what a word it already has means, an
older or plainer form or a function word the definitions do not use, is
said to mean it (`same.yaml` of the language): «Слово «знов» означає те
саме, що «знову».»

The other option a genus question offers is a kind at the genus's own
level (`nsm/lexicon/siblings.yaml`: a whale is an animal, not a plant; a
ship a boat, not a train), neither the sense's genus nor one above or below
it, so it is plausible and the statement alone tells the answer; the first
of them, in an order of the sense's own, that the language has a word for.
A sense whose genus has no kind beside it is not asked. Every word is the language's own
(`nsm/langs/<code>/senses.yaml`); a fact the language lacks a word or a
form for is not told in it.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, replace
from functools import cache

from nsm.core import draws, yamlio
from nsm.core.realize import Language
from nsm.lexicon import senses

# what a record may be about: the genus, then the relations the grammar says
FACTS = ("is", "lives", "in", "of", "from", "for", "does", "where", "has", "very", "not")
SIBLINGS = senses.ROOT / "siblings.yaml"
# kinds of place: a sense of one, or of a kind of one, is somewhere people do
# what its `for` says, not a tool they do it with: «У сараї можна щось
# запасати», not «Сараєм можна…» (the variant `place_kind`)
PLACES = frozenset({"place", "building", "house", "room", "boat", "vehicle"})


@dataclass(frozen=True, slots=True)
class Record:
    sense: str            # the word the record is about
    fact: str             # one of FACTS, or `same`
    arg: str = ""         # the genus, or what the relation names
    other: str = ""       # `is`: the genus offered beside the true one
    first: bool = True    # `is`: the true genus is the first option
    word: str = ""        # `same`: the language's word, and `arg` the one it means
    others: tuple[str, ...] = ()   # `is`: the kinds `other` may be, in the order to try

    @property
    def ids(self) -> frozenset[str]:
        return frozenset(i for i in (self.sense, self.arg, self.other) if i)


def lineage(sense: str) -> set[str]:
    """A sense and every genus above it."""
    net = senses.network()
    found, at = set(), sense
    while at and at not in found:
        found.add(at)
        at = net[at].genus if at in net else ""
    return found


@cache
def siblings() -> dict[str, tuple[str, ...]]:
    """Each kind of `siblings.yaml` and the kinds at its level beside it."""
    found: dict[str, tuple[str, ...]] = {}
    for row in yamlio.loads(SIBLINGS.read_text(encoding="utf-8")):
        for kind in row:
            found[str(kind)] = tuple(str(k) for k in row if k != kind)
    return found


@cache
def made() -> tuple[Record, ...]:
    """Every fact of the network, in its order: the genus first."""
    net = senses.network()
    found = []
    for s in net.values():
        if s.nsm:
            continue
        if s.genus and not s.head and s.pos == "noun":
            mine = lineage(s.id)
            others = [k for k in siblings().get(s.genus, ())
                      if k not in mine and s.genus not in lineage(k)]
            if others:
                n = zlib.crc32(draws.key(s.id).encode())
                k = n % len(others)
                found.append(Record(s.id, "is", s.genus, others[k], n % 2 == 0,
                                    others=tuple(others[k:] + others[:k])))
        for rel, arg in s.relations:
            if rel in FACTS:
                found.append(Record(s.id, rel, arg))
        if s.shape[0] in ("very", "not"):
            found.append(Record(s.id, s.shape[0], s.shape[1]))
    # every sense's forms, which its definition and facts say only some of
    found += [Record(s.id, "forms") for s in net.values() if s.pos in ("noun", "verb", "adj")]
    return tuple(found)


def variant(node, sense: senses.Sense, code: str, arg: str) -> dict:
    """The templates of a fact, by `at_form` (the sense's word says where one
    of it is: «на кухні», «по мосту»), `obj` (the verb it names says its own
    object), `mass` (the sense is said with no plural), `animate` (what the
    relation names is someone), `mass_arg` (what it names is said with no
    plural), `before` and `trait`, `place_kind` (the sense is a kind of
    place), then the genus: a head (`place`, `someone`, `part`), or `kind`."""
    table = senses.words(code)
    own = table.get(sense.id)
    keys = ["at_form"] if own is not None and "at" in dict(own.forms) else []
    keys += senses.framed(code, arg)
    if table.get(sense.id) is not None and table[sense.id].mass:
        keys.append("mass")
    if table.get(arg) is not None and table[arg].animate:
        keys.append("animate")
    if table.get(arg) is not None and table[arg].mass:
        keys.append("mass_arg")
    if table.get(arg) is not None and "in" in dict(table[arg].forms):
        keys.append("in_form")             # «на фермах», as the word says where
    if sense.trait:
        trait = table.get(sense.trait)
        if trait is not None and trait.before:
            keys.append("before")
        keys.append("trait")
    if lineage(sense.id) & PLACES:
        keys.append("place_kind")
    keys.append(sense.genus if sense.head else "kind")
    while isinstance(node, dict) and "say" not in node:
        node = senses.pick(node, *keys)
    return node


def told(lang: Language, r: Record) -> tuple[Record, str]:
    """The record as the language tells it: a genus question with the first
    kind beside the genus the language has a word for."""
    if not r.others:
        return r, render(lang, r)
    for other in r.others:
        one = replace(r, other=other, others=())
        try:
            return one, render(lang, one)
        except senses.Missing:
            continue
    raise senses.Missing(f"{lang.code}: no kind beside {r.arg} to offer for {r.sense}")


def render(lang: Language, r: Record) -> str:
    """The fact said, asked and answered; raises `senses.Missing` where the
    language lacks a word or a form."""
    if r.others:
        return told(lang, r)[1]
    s = senses.network()[r.sense]
    roles = {"W": r.sense, "G": s.genus, "A": s.trait, "X": r.arg, "O": r.other}

    def say(template: str) -> str:
        return capitalized(lang.fill(senses.fill(lang.code, template, roles, plain=True)))
    if r.fact == "forms":
        node = lang.vocabulary["forms"][s.pos]
        word = senses.word_of(lang.code, r.sense)
        keys = (["plural"] if word.gender == "pl" else []) + (["mass"] if word.mass else [])
        if word.mass and not (isinstance(node, dict) and "mass" in node):
            raise senses.Missing(f"{lang.code}: no plural of «{word.word}» to ask for")
        while isinstance(node, dict) and "ask" not in node:
            node = senses.pick(node, *keys)
        return f"> {say(node['ask'])}\n< {say(node['answer'])}"
    if r.fact == "does" and senses.same_stem(senses.word_of(lang.code, r.sense).word,
                                             senses.word_of(lang.code, r.arg).word):
        # "An operator operates": the question answers itself
        raise senses.Missing(f"{lang.code}: «{r.sense}» is said by what it does")
    t = variant(lang.vocabulary[r.fact], s, lang.code, r.arg)
    statement = say(t["say"])
    ask = t["ask" if r.first else "ask_other"] if r.fact == "is" else t["ask"]
    return f"{statement}\n> {say(ask)}\n< {say(t['answer'])}"


def capitalized(text: str) -> str:
    """A capital at the start, past an opening quote."""
    i = next((i for i, ch in enumerate(text) if ch not in "«“„\"¿¡ "), len(text))
    return text[:i] + text[i:i + 1].upper() + text[i + 1:]


@cache
def known(code: str) -> frozenset[str]:
    """The words a language defines: its NSM (English's in
    `concepts/english.yaml`) and every card's word."""
    from nsm import concepts
    from nsm.core import meaning
    if code == "en":
        nsm = concepts.loaded().words | {w for p in concepts.loaded().phrases for w in p.split()}
    else:
        words, phrases = meaning.vocabulary(code)
        nsm = words | {w for p in phrases for w in p.split()}
    cards = {w.lower() for e in meaning.entries(code) for w in (e.word, *e.also)}
    return frozenset(nsm | cards | {w.removeprefix("to ") for w in cards})


@cache
def synonyms(code: str) -> tuple[Record, ...]:
    """The language's own words that mean what a word it defines means
    (`nsm/langs/<code>/same.yaml`): «знов» is «знову», "thus" is "so"."""
    path = senses.LANGS / code / "same.yaml"
    if not path.exists():
        return ()
    from nsm.core import meaning
    # the card the other word is the word of, if any, so the record comes
    # after its definition: "nearly", «знову» are cards; "so", «але» are NSM
    cards = {w.lower().removeprefix("to "): e.id for e in meaning.entries(code)
             for w in (e.word, *e.also)}
    rows = yamlio.loads(path.read_text(encoding="utf-8"))
    return tuple(Record("", "same", str(r["same"]), cards.get(str(r["same"]).lower(), ""),
                        word=str(r["word"])) for r in rows)


def records(lang: Language) -> list[tuple[Record, str]]:
    found = []
    t = lang.vocabulary.get("same")
    for r in synonyms(lang.code):
        said = {"word": r.word, "same": r.arg}
        found.append((r, f"{capitalized(t['say'].format(**said))}\n> {t['ask'].format(**said)}\n"
                         f"< {t['answer'].format(**said)}"))
    for r in made():
        if r.fact not in lang.vocabulary:
            continue
        if r.fact == "forms" and senses.network()[r.sense].pos not in lang.vocabulary["forms"]:
            continue
        try:
            found.append(told(lang, r))
        except senses.Missing:
            continue
    return found
