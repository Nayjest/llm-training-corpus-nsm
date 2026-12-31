"""python -m unittest nsm.test_guess

A pattern hides who and what, so the same question about other people
and things is one pattern; a person in the answer is the order in which
the text names them. A pattern fails only where the generator draws the
answer: a yes-no question about the story, «who had it at first» with
two people in it.
"""

from __future__ import annotations

import random
import unittest
from collections import Counter
from dataclasses import replace

from nsm.core import forms, talk
from nsm.core.realize import Language
from nsm.core.story import Ask, Library, generate
from nsm.guess import (CEILING, DRAWN, FIXED, FIXED_HELD, HELD, LEAST, Masks, bench, fixed,
                       packs, patterns, stuck_shares)


def story(text: str, *pairs: tuple[str, str], type: str = "story") -> dict:
    lines = [text] + [line for q, a in pairs for line in (f"> {q}", f"< {a}")]
    return {"type": type, "split": "train", "text": "\n".join(lines)}


class Bench(unittest.TestCase):

    def test_the_question_alone_answers_who_is_named_first(self):
        # train always names the one who put it first; the bench case
        # does too, so the guesser passes it, with the case's own name
        records = [story(f"{a} put a cup under the bed. {b} came in.",
                         ("Who put the cup under the bed?", f"{a}."))
                   for a, b in [("Mary", "Tom"), ("John", "Anna")] * 3]
        case = {"id": "x", "lang": "en", "skill": "belief",
                "text": "Henry put a ball under the bed. Grace came in.",
                "ask": [{"q": "Who put the ball under the bed?", "expect": ["Henry"]},
                        {"q": "Where is the ball?", "expect": ["under the bed"]}]}
        lines = bench("en", records, [case])
        self.assertIn("passes 1 of 2 bench checks", lines[0])
        self.assertIn("1 have a pattern train asks", lines[0])


class Capped(unittest.TestCase):

    def test_a_pack_share_of_answers_fixed_by_its_scenarios(self):
        masks = Masks.of(Language.load("en"))
        records = [story("John had a ball. Mary took it.", ("Who took the ball?", "Mary."),
                         ("Where is the ball?", "Mary has it."), type="a")]
        found = patterns(records, masks, {"a"})
        stuck = {key for key in found if "took" in key[1]}
        self.assertEqual(stuck_shares(records, masks, {"a": "x"}, stuck), {"x": 0.5})
        # a held line only ever keeps a pack above the cap
        self.assertTrue(all(line > FIXED for line in FIXED_HELD.values()))


class Patterns(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.masks = Masks.of(Language.load("en"))

    def found(self, records):
        return patterns(records, self.masks, {"story"})

    def test_mask(self):
        found = self.found([story("John had a ball. Mary took it.",
                                  ("Is it true that Mary has the ball?", "Yes."),
                                  ("Who has the ball?", "Mary."))])
        self.assertEqual(dict(found[("yesno", "Is it true that P has the X?")]), {"Yes.": 1})
        self.assertEqual(dict(found[("other", "Who has the X?")]), {"P2.": 1})

    def test_genitives_from_name_rules(self):
        de = Masks.of(Language.load("de"))
        self.assertEqual(de.people["annas"], "Anna")
        self.assertEqual(de.people["klaus'"], "Klaus")
        self.assertNotIn("klauss", de.people)
        self.assertEqual(self.masks.people["john's"], "John")

    def test_one_pattern_for_other_names(self):
        found = self.found([story(f"{a} had an apple.", (f"Is it true that {a} has the apple?", "No."))
                            for a in ("John", "Anna", "Peter")])
        self.assertEqual(sum(found[("yesno", "Is it true that P has the X?")].values()), 3)

    def test_fixed_yesno_fails(self):
        same = [story("Mary had a ball.", ("Is it true that Mary has the ball?", "Yes."))] * LEAST
        stuck = fixed(self.found(same))
        self.assertEqual([key[0] for key, _ in stuck], ["yesno"])
        self.assertIn("yesno", DRAWN)

    def test_balanced_yesno_passes(self):
        half = LEAST // 2 + 1
        records = ([story("Mary had a ball.", ("Is it true that Mary has the ball?", "Yes."))] * half
                   + [story("Mary had a ball.", ("Is it true that Mary has the ball?", "No."))] * half)
        self.assertEqual(fixed(self.found(records)), [])

    def test_yesno_wording_varies_by_scene_and_never_by_answer(self):
        library = Library.load()
        scene = generate(library, random.Random(66), "took_one_of_two")
        q = next(q for q in scene.questions if q.priority)
        for code in Language.available():
            lang = Language.load(code)
            forms = set()
            for i in range(256):
                wording, answer = lang.question(q, salt=str(i))
                other, opposite = lang.question(replace(q, yes=not q.yes), salt=str(i))
                self.assertEqual(wording, other)
                self.assertNotEqual(answer, opposite)
                forms.add(wording)
            self.assertEqual(forms, lang.yesno_forms(q.about))
            self.assertGreater(len(forms), 2)

    def test_talk_frames_use_the_turns_and_ignore_the_answer(self):
        lang, library = Language.load("en"), Library.load()
        changed = 0
        for i in range(24):
            said = talk.draw(library, random.Random(i), kind="apology")
            q = next(q for q in said.questions if q.kind is Ask.YESNO)
            flipped = replace(said, questions=[replace(q, yes=not q.yes)])
            wording, answer = forms.pairs(talk.render(lang, said, random.Random(i)))[-1]
            other, opposite = forms.pairs(talk.render(lang, flipped, random.Random(i)))[0]
            self.assertEqual(wording, other)
            self.assertNotEqual(answer, opposite)
            changed += wording != lang.question(q)[0]
        self.assertGreater(changed, 0)

    def test_quantity_cannot_choose_the_question_or_a_correction(self):
        library = Library.load()
        scene = generate(library, random.Random(5), "share")
        questions = [q for q in scene.questions if q.kind is Ask.HOW_MANY]
        self.assertEqual([q.bare for q in questions], [False, True])
        for code in Language.available():
            lang = Language.load(code)
            for q in questions:
                # Same holder and thing. Only the answer changes.
                pairs = [lang.question(replace(q, about=replace(q.about, count=n)))
                         for n in range(1, 7)]
                self.assertEqual(len({text for text, _ in pairs}), 1, (code, pairs))
                self.assertEqual(len({answer for _, answer in pairs}), 6, (code, pairs))

    def test_a_pack_by_the_guesser_of_all(self):
        # the guesser answers «P1» to both: right in one pack, wrong in the other
        one = [story("Mary had a ball.", ("Who had the ball?", "Mary."), type="a")] * 3
        two = [story("John saw Mary. Mary had a ball.", ("Who had the ball?", "Mary."), type="b")]
        records = one + two
        found = patterns(records, self.masks, {"a", "b"})
        self.assertEqual(packs(records, self.masks, {"a": "x", "b": "y"}, found),
                         {"x": (3, 3), "y": (1, 0)})

    def test_a_held_pack_is_above_the_ceiling(self):
        self.assertTrue(all(CEILING < line <= 1 for line in HELD.values()), HELD)

    def test_too_few_records(self):
        few = [story("Mary had a ball.", ("Is it true that Mary has the ball?", "Yes."))] * (LEAST - 1)
        self.assertEqual(fixed(self.found(few)), [])

    def test_first_by_the_order_of_names(self):
        two = self.found([story("Mary had a ball. John took it.",
                                ("Who had the ball at first?", "Mary."))])
        self.assertEqual(dict(two[("first", "Who had the X at first?")]), {"P1": 1})
        one = self.found([story("Mary had a ball.", ("Who had the ball at first?", "Mary."))])
        self.assertEqual(dict(one[("one", "Who had the X at first?")]), {"P1": 1})
        self.assertNotIn("one", DRAWN)

    def test_talk_is_its_own_pattern(self):
        found = self.found([story("Mary had a ball.", ("Is it true that Mary has the ball?", "Yes."),
                                  type="talk")])
        self.assertIn(("yesno", "talk: Is it true that P has the X?"), found)

    def test_other_splits_and_kinds_skipped(self):
        held = dict(story("Mary had a ball.", ("Is it true that Mary has the ball?", "Yes.")),
                    split="test")
        other = story("Mary had a ball.", ("Is it true that Mary has the ball?", "Yes."),
                      type="define")
        self.assertEqual(dict(self.found([held, other])), {})


class Spatial(unittest.TestCase):
    """«Чи м'яч у коробці?» asks a thing's spot or a spot it is not at:
    the relation alone, «у», «на» or «під», does not give the answer."""

    @classmethod
    def setUpClass(cls):
        cls.library = Library.load()

    def asked(self, name: str, seeds: range = range(200)):
        for seed in seeds:
            scene = generate(self.library, random.Random(seed), name)
            yield from (q for q in scene.questions
                        if q.kind is Ask.YESNO and q.about.pred == "thing_at_spot"
                        and not any(p.pred in ("think_spot", "lie_where") for p in scene.props))

    def test_yes_as_often_for_each_relation(self):
        answers: dict[str, Counter] = {}
        for name in ("room", "tidy_up", "tidy_up_told_back", "pack_away", "sort_by_kind"):
            for q in self.asked(name):
                answers.setdefault(q.about.rel, Counter())[q.yes] += 1
        for rel, said in answers.items():
            with self.subTest(rel=rel):
                self.assertGreater(sum(said.values()), 20)
                self.assertTrue(0.3 < said[True] / sum(said.values()) < 0.7, said)

    def test_no_yesno_where_everything_is_in_one_box(self):
        """Everything put in one box: «у коробці» is always so, «на
        коробці» never, so the scene asks neither."""
        self.assertEqual(list(self.asked("tidy_rule")), [])



class Structured(unittest.TestCase):
    """The three rules of the structured records, on records built here."""

    @classmethod
    def setUpClass(cls):
        from nsm.core import structured as records
        cls.texts = [t for _, t in records.records(Language.load("uk"))]

    @staticmethod
    def rows(texts):
        return [{"type": "structured", "split": "train", "text": t} for t in texts]

    def test_the_records_keep_the_rules(self):
        from nsm.guess import structured
        lines, failed = structured("uk", self.rows(self.texts))
        self.assertEqual(failed, 0, lines)

    def test_yes_too_often_fails(self):
        from nsm.guess import structured
        yes = [t for t in self.texts if "\n< Так." in t and "\n< Ні" not in t]
        lines, failed = structured("uk", self.rows(yes))
        self.assertTrue(any("yes-no" in line and "not between" in line for line in lines), lines)

    def test_one_value_looked_up_too_often_fails(self):
        from nsm.guess import structured
        one = next(t for t in self.texts if "\n> Скільки років " in t)
        lines, failed = structured("uk", self.rows([one] * LEAST))
        self.assertTrue(any("lookups of" in line for line in lines), lines)


if __name__ == "__main__":
    unittest.main()


class Unnamed(unittest.TestCase):
    """An answer masks only the things and colours its question names."""

    def test_a_colour_the_question_does_not_name_is_kept(self):
        masks = Masks.of(Language.load("en"))
        records = [story(f"Anna had a {c} cup.", ("Which cup does Anna have?", f"The {c} one."))
                   for c in ("red", "blue", "green")]
        found = patterns(records, masks, {"story"})
        self.assertEqual(len(found[("other", "Which X does P have?")]), 3)

    def test_a_thing_the_question_names_is_masked(self):
        masks = Masks.of(Language.load("en"))
        records = [story(f"Anna had a {t}.", (f"Why did the {t} fall?", f"Because the {t} was heavy."))
                   for t in ("cup", "ball")]
        found = patterns(records, masks, {"story"})
        self.assertEqual(dict(found[("other", "Why did the X fall?")]),
                         {"Because the X was heavy.": 2})
