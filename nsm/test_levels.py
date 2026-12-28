"""python -m unittest nsm.test_levels

A record's layer is the level of what it says, so a model that reads
the release in order meets a card's definition before its word. A
one-pass record gets its layer from the world ids its `*_ids` names
(`nsm/concepts/__init__.py`), a list kept by hand that can miss a word
the grammar adds: the morning of a figure scene, the coins in a box.
This renders every English one-pass record, the word records and some
talks, and fails where the text says a card's word above the record's
layer.

The words are each card's `word` and `also` (`langs/en/definitions.yaml`)
with their regular endings; an irregular form goes unseen. Quoted words
are mentions, not uses: «Does the word “sit” name a thing?»; so is the
word a spelling record asks about, written in its answer in another
case: «Which surname is spelled P-o-w-e-r-s?» — «Powers». A card's word
inside a longer card's is that card's: "capital" of "capital letter" is
no city. Some card words are homographs of a more common word and are
left out (HOMOGRAPHS).
"""

from __future__ import annotations

import functools
import importlib
import random
import re
import unittest

from nsm.concepts import IDS, level_of, loaded, sum_ids, word_ids, world_ids
from nsm.core import arithmetic, kinds, spelling, talk, yamlio
from nsm.core import words as word_records
from nsm.core.realize import LANGS, Language
from nsm.core.story import Library

# a card word that is more often another word: the card, and the other
HOMOGRAPHS = {
    "clock": "o'clock",
    "second": "the second of two",
    "south": "South America",
    "left": "she left; what is left",
    "right": "all right",
    "letter": "a letter one sends",
    "name": "to name a thing",
    "cook": "to cook food",
    "round_off": "a round edge",
}
ONE_PASS = tuple((importlib.import_module(f"nsm.core.{kind}"), IDS[kind]) for kind in kinds.ONE_PASS)
TALKS = 400
QUOTED = re.compile(r"“[^”]*”")
TOKEN = re.compile(r"[\w'-]+")


def forms(word: str) -> set[str]:
    """A word with its regular endings: "pencils", "divided", "sings"; a
    noun of more words takes its plural on the last one too: "capital
    letters"."""
    verb = word.startswith("to ")
    head, _, rest = word.removeprefix("to ").partition(" ")
    tail = f" {rest}" if rest else ""
    found = {head}
    if head.endswith("y") and head[-2:-1] not in "aeiou":
        found |= {head[:-1] + "ies", head[:-1] + "ied"}
    elif head.endswith(("s", "sh", "ch", "x", "z")):
        found |= {head + "es"}
    else:
        found |= {head + "s"}
    if verb:
        stem = head[:-1] if head.endswith("e") else head
        found |= {stem + "ed", stem + "ing"}
    last = {f"{head} {f}" for f in forms(rest)} if rest and not verb else set()
    return {f + tail for f in found} | last


@functools.cache
def card_forms() -> dict[str, tuple[tuple[str, int, tuple[str, ...]], ...]]:
    """Every explicated card but a homograph, its word forms grouped by
    the form's first word: (form, words in it, the cards it names)."""
    concepts = loaded()
    found: dict[str, dict[str, tuple[int, set[str]]]] = {}
    for entry in yamlio.loads((LANGS / "en" / "definitions.yaml").read_text(encoding="utf-8")):
        card = concepts.cards.get(entry["id"])
        if card is None or card.draft or entry["id"] in HOMOGRAPHS:
            continue
        for w in [entry["word"], *(entry.get("also") or [])]:
            for form in forms(w):
                key = form.lower()
                # `card_matches` finds a form by its tokens: a form whose words
                # are not whole tokens («o’clock», «e.g.») would never be found
                if TOKEN.findall(key) != key.split(" "):
                    raise ValueError(f"{entry['id']}: «{form}» is not whole words "
                                     "split by single spaces; card_matches cannot find it")
                head = found.setdefault(key.split(" ")[0], {})
                count, cards = head.get(key, (len(key.split(" ")), set()))
                cards.add(entry["id"])
                head[key] = (count, cards)
    return {first: tuple((form, count, tuple(sorted(cards)))
                         for form, (count, cards) in head.items())
            for first, head in found.items()}


def card_matches(plain: str) -> dict[str, list[tuple[int, int]]]:
    """Each card's forms in `plain`, at their spans. A form is a sequence
    of whole tokens: the pattern it replaces required `(?<![\\w'-])` and
    `(?![\\w'-])` around it, so a token is `TOKEN`'s match."""
    forms_by_first = card_forms()
    tokens = [(m.group(0).lower(), m.start(), m.end()) for m in TOKEN.finditer(plain)]
    found: dict[str, list[tuple[int, int]]] = {}
    for i, (word, start, _) in enumerate(tokens):
        for form, count, cards in forms_by_first.get(word, ()):
            if i + count <= len(tokens):
                end = tokens[i + count - 1][2]
                if plain[start:end].lower() == form:
                    for card in cards:
                        found.setdefault(card, []).append((start, end))
    return found


def english(lang: Language, kind: str, r, text: str) -> str:
    """The English of a record with two languages: a word of another
    language («war», «son») is no English card word."""
    if kind == "translate":
        from nsm.core import translate
        from nsm.test_translate import parts
        told = parts(lang.code, r, text)
        if r.shape in translate.WORDED or r.shape == "say":   # the quoted is a mention
            told = told[:1] + told[2:]
        return "\n".join(said for code, said in told if code == lang.code)
    if kind == "conversation" and r.switch:
        from nsm.core import conversation
        ask = conversation.asking(lang, r)[0]
        first = conversation.switched(lang, r)
        cut = [i for i in (text.find(ask), text.find(first[0][3]) if first else -1) if i >= 0]
        return text[:min(cut)] if cut else text
    return text


@functools.cache
def records() -> list[tuple[str, int, str]]:
    """Every English one-pass record, word record and some talks: the
    type, the layer the release gives it and the text."""
    lang, library = Language.load("en"), Library.load(None)
    found = [("arithmetic", level_of(sum_ids(s)), text)
             for s, text in arithmetic.records(lang, library, random.Random(1))]
    for module, ids in ONE_PASS:
        kind = module.__name__.rsplit(".", 1)[1]
        if kind != "spelling":
            found += [(kind, level_of(ids(r)), english(lang, kind, r, text))
                      for r, text in module.records(lang)]
    # the word a spelling record asks about is a mention in any case
    found += [("spelling", level_of(IDS["spelling"](r)),
               re.sub(re.escape(r.word), "“”", text, flags=re.I) if r.word else text)
              for r, text in spelling.records(lang)]
    found += [("words", level_of(word_ids(q)), text)
              for q, text in word_records.records(lang, library)]
    rng = random.Random(7)
    for _ in range(TALKS):
        said = talk.draw(library, rng)
        found.append(("talk", level_of(world_ids(said)),
                      talk.render(lang, said, random.Random(rng.getrandbits(64)))))
    return found


class Layers(unittest.TestCase):

    def test_no_card_word_above_the_layer(self):
        levels = loaded().levels
        above: dict[tuple[str, str], str] = {}
        for kind, layer, text in records():
            plain = QUOTED.sub("", text)
            spans = card_matches(plain)
            # A match is not alone if a strictly longer match of any card
            # covers it. Sorting the spans by start and keeping the farthest
            # end seen answers that for every span once, instead of trying
            # every span against every other.
            all_spans = sorted({span for found in spans.values() for span in found})
            covered: set[tuple[int, int]] = set()
            best_end = -1
            at = 0
            while at < len(all_spans):
                start = all_spans[at][0]
                end = at
                group_end = -1
                while end < len(all_spans) and all_spans[end][0] == start:
                    group_end = max(group_end, all_spans[end][1])
                    end += 1
                for a, b in all_spans[at:end]:
                    if best_end >= b or group_end > b:
                        covered.add((a, b))
                best_end = max(best_end, group_end)
                at = end
            for card, found in spans.items():
                alone = [span for span in found if span not in covered]
                if levels[card] > layer and alone:
                    a, b = alone[0]
                    above.setdefault((kind, card), f"«{plain[a:b]}» on layer {layer} "
                                     f"< {levels[card]}: {text[:120]!r}")
        self.assertEqual({}, above)

    def test_forms(self):
        self.assertEqual(forms("to divide"), {"divide", "divides", "divided", "dividing"})
        self.assertEqual(forms("candy"), {"candy", "candies", "candied"})
        self.assertEqual(forms("box"), {"box", "boxes"})
        self.assertLessEqual({"capital letter", "capital letters"}, forms("capital letter"))

    def test_a_talk_is_never_from_a_scene_one_language_tells(self):
        library, rng = Library.load(None), random.Random(3)
        only = {name for name, s in library.scenarios.items() if s.langs}
        self.assertTrue(only)
        for _ in range(1000):
            self.assertNotIn(talk.draw(library, rng).pattern, only)


if __name__ == "__main__":
    unittest.main()
