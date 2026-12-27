"""python -m unittest nsm.test_repeats

A text that says a thing once where it means once. Two predicates may
share a variant — Ukrainian `feel_bad` and `feel_disappointed` both say
«засмутився» — and the second takes another: «Він засмутився. … Він
розчарувався», not «Він засмутився» twice. A Polish doubled verb keeps
its weak pronoun on the first verb, not between the two: «Szukała go i
szukała», «Anna jej szukała i szukała», never «Szukała i go szukała».
"""

from __future__ import annotations

import random
import re
import unittest

from nsm import validate
from nsm.core.realize import Language, _State
from nsm.core.story import Library, generate

LANGS = tuple(Language.available())
SEEDS = 40


class SharedVariant(unittest.TestCase):

    def test_another_predicate_said_it(self):
        uk = Language.load("uk")
        shared = set(uk.templates["feel_bad"]) & set(uk.templates["feel_disappointed"])
        self.assertTrue(shared)            # not a test of nothing
        for template in shared:
            for seed in range(20):
                state = _State(rng=random.Random(seed))
                state.last_template["feel_bad"] = template
                self.assertNotEqual(uk.template_for("feel_disappointed", state), template)

    def test_no_sentence_twice_in_get_it(self):
        library = Library.load(None)
        scenes = validate.drawn(library, "get_it", 0)[1]
        for code in LANGS:
            lang = Language.load(code)
            for scene in scenes:
                for seed in range(SEEDS):
                    text = lang.render(scene, rng=random.Random(seed))
                    same = [p for p in validate.thin_text(lang, scene, text)
                            if p.startswith("same-sentence")]
                    self.assertEqual(same, [], text)


class DoubledVerb(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.pl = Language.load("pl")

    def test_rewrite(self):
        cases = {
            "Szukała i szukała go.": "Szukała go i szukała.",
            "Szukał i szukał jej i w końcu ją znalazł.": "Szukał jej i szukał i w końcu ją znalazł.",
            "Anna szukała i szukała go.": "Anna go szukała i szukała.",
            "Szukał i szukał, ale nie znalazł.": "Szukał i szukał, ale nie znalazł.",
            "Michał go nie widział.": "Michał go nie widział.",
        }
        for before, after in cases.items():
            self.assertEqual(self.pl._euphonic(before), after)

    def test_stories(self):
        library = Library.load(None)
        between = re.compile(r"\b(\w+) i (?:go|ją|je|jej|mu|ich) (\w+)\b")
        doubled = 0
        for name in ("hide_find", "false_belief"):
            for seed in range(SEEDS * 3):
                scene = generate(library, random.Random(seed), name)
                text = self.pl.render(scene, rng=random.Random(seed))
                for m in between.finditer(text):
                    self.assertNotEqual(m.group(1).lower(), m.group(2).lower(), text)
                doubled += len(re.findall(r"\b(\w+) (?:go|jej) i \1\b", text, re.I))
        self.assertTrue(doubled)           # the doubled verb is still said


if __name__ == "__main__":
    unittest.main()
