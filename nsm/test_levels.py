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
are mentions, not uses: «Does the word “sit” name a thing?». Some card
words are homographs of a more common word and are left out (HOMOGRAPHS).
"""

from __future__ import annotations

import functools
import random
import re
import unittest

from nsm.concepts import (calendar_ids, clock_ids, estimate_ids, explain_ids, figure_ids,
                          game_ids, geography_ids, grid_ids, history_ids, level_of, loaded,
                          logic_ids, measure_ids, mind_ids, number_ids, people_ids,
                          predict_ids, program_ids, relation_ids, science_ids, sequence_ids,
                          shape_ids, steps_ids, sum_ids, word_ids, world_ids)
from nsm.core import (arithmetic, calendar, clock, estimate, explain, figure, game, geography,
                      grid, history, logic, measure, mind, numbers, people, predict, program,
                      relation, science, sequence, shape, steps, talk, yamlio)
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
}
ONE_PASS = ((clock, clock_ids), (calendar, calendar_ids), (explain, explain_ids),
            (science, science_ids), (measure, measure_ids), (geography, geography_ids),
            (history, history_ids), (grid, grid_ids), (shape, shape_ids),
            (numbers, number_ids), (logic, logic_ids), (relation, relation_ids),
            (sequence, sequence_ids), (mind, mind_ids), (predict, predict_ids),
            (steps, steps_ids), (estimate, estimate_ids), (people, people_ids),
            (figure, figure_ids), (game, game_ids), (program, program_ids))
TALKS = 400
QUOTED = re.compile(r"“[^”]*”")


def forms(word: str) -> set[str]:
    """A word with its regular endings: "pencils", "divided", "sings"."""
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
    return {f + tail for f in found}


@functools.cache
def card_words() -> dict[str, re.Pattern]:
    """Every explicated card but a homograph, with a pattern of its words."""
    concepts = loaded()
    found = {}
    for entry in yamlio.loads((LANGS / "en" / "definitions.yaml").read_text(encoding="utf-8")):
        card = concepts.cards.get(entry["id"])
        if card is None or card.draft or entry["id"] in HOMOGRAPHS:
            continue
        words = sorted({f for w in [entry["word"], *(entry.get("also") or [])] for f in forms(w)},
                       key=len, reverse=True)
        found[entry["id"]] = re.compile(
            r"(?<![\w'-])(?:" + "|".join(map(re.escape, words)) + r")(?![\w'-])", re.I)
    return found


@functools.cache
def records() -> list[tuple[str, int, str]]:
    """Every English one-pass record, word record and some talks: the
    type, the layer the release gives it and the text."""
    lang, library = Language.load("en"), Library.load(None)
    found = [("arithmetic", level_of(sum_ids(s)), text)
             for s, text in arithmetic.records(lang, library, random.Random(1))]
    for module, ids in ONE_PASS:
        kind = module.__name__.rsplit(".", 1)[1]
        found += [(kind, level_of(ids(r)), text) for r, text in module.records(lang)]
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
            for card, pattern in card_words().items():
                if levels[card] > layer and (found := pattern.search(plain)):
                    above.setdefault((kind, card), f"«{found.group(0)}» on layer {layer} "
                                     f"< {levels[card]}: {text[:120]!r}")
        self.assertEqual({}, above)

    def test_forms(self):
        self.assertEqual(forms("to divide"), {"divide", "divides", "divided", "dividing"})
        self.assertEqual(forms("candy"), {"candy", "candies", "candied"})
        self.assertEqual(forms("box"), {"box", "boxes"})

    def test_a_talk_is_never_from_a_scene_one_language_tells(self):
        library, rng = Library.load(None), random.Random(3)
        only = {name for name, s in library.scenarios.items() if s.langs}
        self.assertTrue(only)
        for _ in range(1000):
            self.assertNotIn(talk.draw(library, rng).pattern, only)


if __name__ == "__main__":
    unittest.main()
