"""python -m unittest nsm.test_details

Details (core/details.py): what the scene already knows of a thing, said
beside it — «Я знайшла чашку, яку так довго шукала», «Я не дала тобі
груші, яку ти так хотіла з'їсти» — and a want that says what for:
«Ірина дуже хотіла почитати книжку».

A detail rests on a fact the scene held: a search before the find, a
want before or when the thing came. Its relative word agrees with the
thing; no one else in the clause could be taken for who wanted or
searched; a text says one at most, and the questions and answers never
say it. A want says what for only of a thing with a use, once a thing.
A dictionary example says neither: its level is the words it shows.
"""

from __future__ import annotations

import random
import re
import unittest
from unittest import mock

from nsm.core import realize, talk
from nsm.core.details import KINDS, use_of
from nsm.core.realize import Language
from nsm.core.story import Concept, Library, generate
from nsm.lexicon.defrule import candidates, definition_rule
from nsm.lexicon.examples import Examples
from nsm.lexicon.model import Lexicon

LANGS = tuple(Language.available())
TALKS = 150
STORIES = ("hide_find", "false_belief", "give_grandparent", "high_thing", "asked_twice")
SEEDS = 15


class Said:
    """What the realizer says beside things while on, every detail it
    may say said (`DETAIL_RATE` 1): each detail with the clause it ends,
    and each want with the template it was told by."""

    def __init__(self):
        self.details: list[tuple] = []     # (lang, detail, prop, subject role, persons, clause)
        self.wants: list[tuple] = []       # (prop, key, state)

    def __enter__(self):
        detail, purposed = Language._detail, Language._purposed

        def spy_detail(lang, prop, template, text, subject_role, state, joined_to):
            before = state.detailed
            out = detail(lang, prop, template, text, subject_role, state, joined_to)
            if state.detailed is not before:
                self.details.append((lang, state.detailed, prop, subject_role,
                                     dict(state.persons), out[len(text):]))
            return out

        def spy_purposed(lang, prop, state):
            key = purposed(lang, prop, state)
            self.wants.append((prop, key, state))
            return key

        self.patches = [mock.patch.object(Language, "_detail", spy_detail),
                        mock.patch.object(Language, "_purposed", spy_purposed),
                        mock.patch.object(realize, "DETAIL_RATE", 1.0)]
        for patch in self.patches:
            patch.start()
        return self

    def __exit__(self, *exc):
        for patch in self.patches:
            patch.stop()


class Told:
    """One text, the facts it was told from and what was said beside."""

    def __init__(self, kind, text, since, details, wants):
        self.kind, self.text, self.since = kind, text, since
        self.details, self.wants = details, wants
        story, _, asked = text.partition("\n>")
        self.story, self.asked = story, asked


class Details(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        library = Library.load(None)
        rng = random.Random(0)
        talks = [(talk.draw(library, rng), rng.getrandbits(64)) for _ in range(TALKS)]
        scenes = [(generate(library, random.Random(seed), name), seed)
                  for name in STORIES for seed in range(SEEDS)]
        cls.told: dict[str, list[Told]] = {}
        for code in LANGS:
            lang = Language.load(code)
            cls.told[code] = []
            with Said() as said:
                for drawn, seed in talks:
                    d, w = len(said.details), len(said.wants)
                    text = talk.render(lang, drawn, random.Random(seed))
                    cls.told[code].append(Told("talk", text, drawn.since,
                                               said.details[d:], said.wants[w:]))
                for scene, seed in scenes:
                    d, w = len(said.details), len(said.wants)
                    text = lang.render(scene, rng=random.Random(seed))
                    cls.told[code].append(Told("story", text, scene.since,
                                               said.details[d:], said.wants[w:]))

    def all_details(self, code=None):
        return [(told, *said) for c in ([code] if code else LANGS)
                for told in self.told[c] for said in told.details]

    def test_details_are_said(self):
        """Not a test of nothing: talks say both kinds where the words
        show who («я», «ти», «chciałam»). English says a detail only of
        a thing named before ("the key that…"), and a found thing is
        news ("I found a key"): only what was wanted, in apologies.
        Spanish «quería» does not show who: its talks say none."""
        expected = {"en": {"wanted"}, "pl": {"searched", "wanted"}, "uk": {"searched", "wanted"}}
        for code, kinds in expected.items():
            said = {d.key.partition("_")[0] for _, _, d, *_ in self.all_details(code)}
            self.assertEqual(said, kinds, code)
        self.assertTrue([t for t in self.told["es"] if t.kind == "story" and t.details])

    def test_a_detail_rests_on_a_fact(self):
        for told, lang, d, prop, *_ in self.all_details():
            kind = KINDS[d.key.partition("_")[0]]
            fact = (kind.fact, d.who.key, d.thing.key)
            self.assertIn(fact, told.since, told.text)
            held = told.since[fact]
            self.assertTrue(held < prop.moment if kind.strict else held <= prop.moment,
                            (fact, held, prop.moment, told.text))
            self.assertTrue(d.thing.concept is not Concept.PERSON and d.who.concept is Concept.PERSON)
            if kind.by_use:
                self.assertEqual(d.key, f"wanted_{use_of(d.thing)}")

    def test_the_relative_word_agrees_with_the_thing(self):
        """«груші, яку», «огірка, який», «яблука, яке»: in every gender."""
        genders = set()
        for told, lang, d, prop, role, persons, clause in self.all_details():
            template = " ".join(realize._listed(lang.templates[f"detail_{d.key}"]))
            case = re.search(r"\{patient:(\w+)", template)[1]
            gender = lang.gender(d.thing)
            word = lang.pronouns[case][gender]
            self.assertRegex(clause, rf"(^|\W){re.escape(word)}(\W|$)", (word, told.text))
            if lang.code == "uk":
                genders.add(gender)
        self.assertEqual(genders, {"m", "f", "n"})

    def test_no_one_else_could_be_meant(self):
        """Who wanted or searched is the clause's subject, with no one
        of the same gender beside it, or «я», «ти»."""
        for told, lang, d, prop, role, persons, clause in self.all_details():
            subject = prop.args.get(role)
            if subject is not None and subject.key == d.who.key:
                others = [e for e in prop.args.values()
                          if e.concept is Concept.PERSON and e.key != d.who.key]
                self.assertFalse([e for e in others if lang.gender(e) == lang.gender(d.who)],
                                 told.text)
            else:
                self.assertIn(persons.get(d.who.key), ("1", "2"), told.text)

    def test_one_detail_a_text_and_never_asked(self):
        """Counted as the text says them: a talk may render a clause to
        try it and drop it («…сказала, що…» joined, or a sentence of its
        own), and what was dropped was not said."""
        for code in LANGS:
            for told in self.told[code]:
                said = {clause.strip(" ,") for *_, clause in told.details}
                said = {s for s in said if s in told.story}
                self.assertLessEqual(sum(told.story.count(s) for s in said), 1, told.text)
                for s in said:
                    self.assertNotIn(s, told.asked, told.text)

    def test_a_want_says_what_for_once_a_thing(self):
        """A want told in another order is tried and may be taken back
        (`compose.reordered`): of a want told twice, the last telling is
        the text's."""
        purposed = plain = 0
        for code in LANGS:
            for told in self.told[code]:
                things = []
                last = {(prop.pred, prop.moment, tuple(sorted((r, e.key) for r, e in prop.args.items()))):
                        (prop, key, state) for prop, key, state in told.wants}
                for prop, key, state in last.values():
                    use = use_of(prop.args.get("patient"))
                    if key == prop.pred:
                        plain += bool(use)
                        continue
                    purposed += 1
                    self.assertEqual(key, f"{prop.pred}_{use}", told.text)
                    things.append(prop.args["patient"].key)
                self.assertEqual(len(things), len(set(things)), told.text)
        self.assertTrue(purposed and plain > purposed, (purposed, plain))

    def test_no_detail_in_a_dictionary_example(self):
        """The example's level is the words it shows: no «почитати» or
        «шукала» the scene did not say (`nsm.lexicon.defrule --check`)."""
        library, lang = Library.load(None), Language.load("uk")
        lex, examples, rng = Lexicon.load(), Examples(lang, library), random.Random(0)
        for word in candidates(lex, library):
            scene = examples.scene_for(word, random.Random(1), consequences=True)
            self.assertEqual(scene.since, {}, word.lemma)
        with Said() as said:
            for _ in range(20):
                definition_rule(lex, library, lang, rng, examples=examples)
        self.assertFalse(said.details)
        self.assertFalse([key for prop, key, _ in said.wants if key != prop.pred])


if __name__ == "__main__":
    unittest.main()
