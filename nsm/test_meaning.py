"""python -m unittest nsm.test_meaning

Definition records (core/meaning.py), and above all the deeper ones: a
card said again, at a higher level, with cards a reader meets after it
(«surprised» with "to expect"). Each is asked once, with the words it
uses that the card's own definition does not; the validator matches
each question to the one deeper definition it can be, and fires on one
asked twice, asked with other words or not asked.
"""

from __future__ import annotations

import functools
import unittest
from unittest import mock

from nsm import validate
from nsm.concepts import loaded
from nsm.core import meaning
from nsm.core.realize import Language

LANGS = tuple(Language.available())
load = functools.cache(Language.load)


class Deeper(unittest.TestCase):

    def test_every_language_says_every_deeper_definition(self):
        cards = sum(map(len, loaded().deeper.values()))
        for code in LANGS:
            self.assertEqual(len(meaning.deeper_entries(code)), cards, code)
            self.assertEqual(meaning.problems(code), [], code)

    def test_asked_with_the_new_words_at_their_level(self):
        c = loaded()
        for e in meaning.deeper_entries("en"):
            card = next(e2 for e2 in meaning.entries("en") if e2.id == e.id)
            self.assertGreaterEqual(e.level, card.level, e.id)
            self.assertTrue(1 <= len(e.via) <= meaning.VIA, e.id)
            self.assertNotEqual(e.lines, card.lines, e.id)
            d = c.deeper[e.id][e.index - 1]        # counted from 1
            self.assertEqual(e.level, c.deeper_level(d), e.id)

    def test_surprised_is_said_with_expect(self):
        e = next(e for e in meaning.deeper_entries("en") if e.id == "surprised")
        self.assertIn("to expect", e.via)


class Validator(unittest.TestCase):

    def mutated(self, code: str, change) -> list[str]:
        lang = load(code)
        records = change(lang, meaning.records(lang))
        with mock.patch.object(meaning, "records", lambda _: records):
            return validate.meanings(lang)

    def deeper(self, lang, records):
        frames = {meaning.deeper_frame(lang, e) for e in meaning.deeper_entries(lang.code)}
        return [i for i, (_, _, text) in enumerate(records) if text[2:].split("\n")[0] in frames]

    def test_the_records_are_clean(self):
        for code in LANGS:
            self.assertEqual(validate.meanings(load(code)), [], code)

    def test_one_left_out_is_found(self):
        def drop(lang, records):
            i = self.deeper(lang, records)[0]
            return records[:i] + records[i + 1:]
        found = self.mutated("uk", drop)
        # its reverse record is left with no definition asked for it either
        self.assertEqual(len(found), 2, found)
        self.assertIn("is not asked", found[0])
        self.assertIn("defines no card", found[1])

    def test_one_asked_twice_is_found(self):
        def twice(lang, records):
            i = self.deeper(lang, records)[0]
            return records + [records[i]]
        found = self.mutated("en", twice)
        self.assertTrue(any("asked twice" in f for f in found), found)

    def test_one_asked_with_other_words_is_found(self):
        def other(lang, records):
            i = self.deeper(lang, records)[0]
            e, word, text = records[i]
            ask, answer = text.split("\n")
            via = meaning.deeper_entries(lang.code)
            stranger = next(d for d in via if d.via != e.via and len(d.via) == len(e.via))
            wrong = meaning.deeper_frame(lang, meaning.Entry(**{
                **{f: getattr(e, f) for f in e.__dataclass_fields__}, "via": stranger.via}))
            return records[:i] + [(e, word, f"> {wrong}\n{answer}")] + records[i + 1:]
        found = self.mutated("pl", other)
        self.assertTrue(any("no card with these words" in f for f in found), found)

    def test_a_person_in_another_form_is_found(self):
        def other(lang, records):
            return [(e, w, t.replace("> Хто така мати?", "> Хто такий мати?")
                     .replace("> Розкажи, хто така мати.", "> Розкажи, хто такий мати."))
                    for e, w, t in records]
        found = self.mutated("uk", other)
        self.assertTrue(any("does not agree with the form of mother" in f for f in found), found)

    def test_a_thing_left_out_is_found(self):
        def drop(lang, records):
            return [r for r in records if not r[2].startswith(("> Що таке хліб?", "> Що це таке — хліб?",
                                                                 "> Розкажи, що таке хліб."))]
        found = self.mutated("uk", drop)
        self.assertEqual(found, ["meaning: bread is not asked as a thing or a person with its definition"])

    def test_every_frame_of_define(self):
        lang = load("es")
        made = meaning.records(lang)
        for e in meaning.entries("es"):
            asked = [t for c, w, t in made if c.id == e.id and w == e.word and c.index == 0]
            self.assertEqual(len(asked), len(meaning.frames(lang, "define")) + 1 + bool(e.what or e.who))


if __name__ == "__main__":
    unittest.main()
