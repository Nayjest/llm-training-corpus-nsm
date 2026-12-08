"""python -m unittest nsm.test_forms

A presentation form lays out what the plain text says and adds nothing:
the same story, the same questions and answers. A title names what the
scene is about; a question asked first is answered right after the
text. The form is the scene's own draw, so it never moves the scenes
that follow, and the checks read every form back.
"""

from __future__ import annotations

import random
import unittest
from unittest import mock

from nsm import validate
from nsm.core import forms
from nsm.core.realize import Language, capitalized
from nsm.core.story import Library, generate
from nsm.guess import Masks, patterns


class Forms(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.library = Library.load()
        cls.en = Language.load("en")
        cls.uk = Language.load("uk")

    def scene(self, name: str, seed: int = 0):
        return generate(self.library, random.Random(seed), name)

    def test_every_form_says_the_plain_text(self):
        for name in ("false_belief", "share", "see_doctor", "guest", "feed_cat"):
            for lang in (self.en, self.uk):
                with self.subTest(name=name, lang=lang.code):
                    self.assertEqual(validate.layouts(lang, self.scene(name)), [])

    def test_question_first_is_answered_after_the_text(self):
        scene = self.scene("false_belief")
        text = self.en.render(scene)
        out = forms.lay(self.en, scene, text, "asked_first")
        first, story, answer = out.split("\n")[:3]
        self.assertTrue(first.startswith("> "))
        self.assertTrue(any(first.endswith(f) for f in forms.listed(self.en.forms["asked_first"])))
        self.assertEqual(story, text.split("\n")[0])
        self.assertTrue(answer.startswith("< "))
        self.assertEqual(len(forms.pairs(out)), len(forms.pairs(text)))

    def test_title_names_the_thing_or_the_people(self):
        nom = lambda e: self.en.noun(e, "nom", known=True)
        for seed in range(8):
            scene = self.scene("false_belief", seed)
            people, things = forms._central(scene)
            first = forms._first_said(scene)
            a, b = sorted(people[:2], key=first)
            options = {capitalized(f"{nom(a)} and {nom(b)}")}
            if things:
                options |= {capitalized(nom(things[0])),
                            capitalized(f"{nom(people[0])} and {nom(things[0])}")}
            with self.subTest(seed=seed):
                self.assertIn(forms.title(self.en, scene), options)

    def test_no_title_from_a_kind_or_a_count(self):
        for name in ("ask_by_kind", "eat_some", "pick_trait"):
            for seed in range(6):
                scene = self.scene(name, seed)
                things = forms._central(scene)[1]
                renamed = {e.key for p in scene.props for e in p.args.values()
                           if e.object in self.library.kinds}
                with self.subTest(name=name, seed=seed):
                    self.assertFalse({e.key for e in things} & renamed)
                    self.assertFalse([e for e in things if e.alike])

    def test_a_title_body_is_the_story(self):
        scene = self.scene("guest")
        text = self.uk.render(scene)
        out = forms.lay(self.uk, scene, text, "titled")
        self.assertEqual(forms.body(out), [text.split("\n")[0]])
        self.assertEqual(out.split("\n")[0], forms.title(self.uk, scene))

    def test_form_is_the_scene_own(self):
        """Laying a scene out draws nothing from the shared stream, and
        the same scene is laid out the same way."""
        a, b = random.Random(7), random.Random(7)
        one = generate(self.library, a, "false_belief")
        forms.render(self.en, one, random.Random(1))
        again = generate(self.library, b, "false_belief")
        self.assertEqual(repr(generate(self.library, a, "share").props),
                         repr(generate(self.library, b, "share").props))
        self.assertEqual(forms.layout(one), forms.layout(again))
        self.assertEqual(forms.title(self.en, one), forms.title(self.en, again))

    def test_layouts_catches_a_strange_title(self):
        scene = self.scene("false_belief")
        with mock.patch.object(forms, "title", return_value="The dragon"):
            found = validate.layouts(self.en, scene)
        self.assertTrue(any("dragon" in f for f in found), found)

    def test_guess_reads_a_question_asked_first(self):
        frame = forms.listed(self.en.forms["asked_first"])[0]
        text = f"> Who took the ball? {frame}\nJohn had a ball. Mary took it.\n< Mary."
        found = patterns([{"type": "story", "split": "train", "text": text}],
                         Masks.of(self.en), {"story"})
        self.assertEqual(dict(found[("other", "Who took the X?")]), {"P2.": 1})

    def test_layout_weights(self):
        drawn = {forms.layout(self.scene(name, seed)) for name in ("share", "false_belief")
                 for seed in range(40)}
        self.assertEqual(drawn, set(forms.LAYOUTS))


if __name__ == "__main__":
    unittest.main()
