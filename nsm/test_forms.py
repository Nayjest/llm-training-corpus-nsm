"""python -m unittest nsm.test_forms

A presentation form lays out what the plain text says and adds nothing:
the same story, the same questions and answers. A title names what the
scene is about; a question asked first is answered right after the
text; a list tells one step a line, in the order it happened; a table
says who has what or what lies where at first, and the text the rest. The form is the scene's own draw, so it never moves the scenes
that follow, and the checks read every form back.
"""

from __future__ import annotations

import random
import unittest
from unittest import mock

from nsm import validate
from nsm.core import forms
from nsm.core.realize import Language, capitalized, steps
from nsm.core.story import Ask, Library, generate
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
        for name in ("false_belief", "share", "see_doctor", "guest", "feed_cat",
                     "morning_told_back", "get_it", "room", "swap_colors", "compare"):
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

    def test_a_list_tells_what_happened_in_time_order(self):
        """«Before that he had gotten dressed» becomes its own line, in
        its place: the list's order is the order of what happened."""
        scene = self.scene("morning_told_back")
        self.assertIn("Before that", self.en.render(scene, with_questions=False))
        out = self.en.render(scene, listed=True)
        lines = forms.body(out)
        self.assertEqual([line.split(". ", 1)[0] for line in lines],
                         [str(i) for i in range(1, len(lines) + 1)])
        self.assertNotIn("Before that", out)
        self.assertNotIn(" had ", out.split("\n>")[0])
        self.assertEqual(lines[2], f"3. {lines[2][3:].split()[0]} got dressed.")
        self.assertEqual(len(forms.pairs(out)), len(forms.pairs(self.en.render(scene))))

    def test_next_is_the_next_line(self):
        """«What happened after that» is answered by the line after the
        one it asks about: what comes of an event stays on its line."""
        asked = 0
        for name in ("false_belief", "heard_lie", "box_moved", "get_it", "morning_told_back"):
            for seed in range(10):
                scene = self.scene(name, seed)
                _, lines = steps(scene.props)
                where = {id(p): i for i, line in enumerate(lines) for p in line}
                for q in scene.questions:
                    if q.kind is Ask.NEXT:
                        asked += 1
                        self.assertEqual(where[id(q.other)], where[id(q.about)] + 1, name)
        self.assertGreater(asked, 5)

    def test_layouts_catches_a_broken_list(self):
        scene = next(s for s in (self.scene("false_belief", seed) for seed in range(20))
                     if "\n< No." in self.en.render(s))
        render = Language.render

        def broken(lang, scene, *args, listed=False, **kwargs):
            out = render(lang, scene, *args, listed=listed, **kwargs)
            return out.replace("\n2. ", "\n3. ").replace("\n< No.", "\n< Yes.") if listed else out

        with mock.patch.object(Language, "render", autospec=True, side_effect=broken):
            found = validate.layouts(self.en, scene)
        self.assertTrue(any(f.startswith("listed: numbered") for f in found), found)
        self.assertTrue(any(f.startswith("listed: other answers") for f in found), found)

    def test_a_list_needs_two_steps(self):
        self.assertFalse(forms.listable(self.scene("room")))
        self.assertTrue(forms.listable(self.scene("get_it")))
        with mock.patch.object(forms, "layout", return_value="listed"):
            self.assertNotIn("\n1. ", forms.render(self.uk, self.scene("room")))
            self.assertIn("\n1. ", forms.render(self.uk, self.scene("get_it")))

    def test_which_opening_a_table_says(self):
        kinds = {name: forms.tabled(self.scene(name))[0]
                 for name in ("compare", "swap_colors", "room", "box_moved", "two_into_one",
                              "get_it")}
        self.assertEqual(kinds, {"compare": "has", "swap_colors": "has", "room": "where",
                                 "box_moved": "", "two_into_one": "", "get_it": ""})

    def test_a_table_says_the_opening_and_the_text_the_rest(self):
        scene = self.scene("swap_colors")
        _, facts = forms.tabled(scene)
        out = forms.table(self.en, scene)
        lines = out.split("\n")
        self.assertEqual(lines[:3], ["At the beginning:", "| Who | What |", "|---|---|"])
        self.assertEqual(len(lines[3:3 + len(facts)]), 2)
        for fact, line in zip(facts, lines[3:]):
            self.assertEqual(line, f"| {self.en.noun(fact.args['holder'], 'nom')} | "
                                   f"{capitalized(self.en.noun(fact.args['theme'], 'nom', bare=True))} |")
        prose = lines[3 + len(facts)]
        self.assertFalse(prose.startswith(">"))
        self.assertNotIn(" had a ", prose)                      # the table said it
        self.assertIn(prose.split()[0], {self.en.noun(f.args["holder"], "nom") for f in facts})
        self.assertEqual(len(forms.pairs(out)), len(forms.pairs(self.en.render(scene))))

    def test_a_table_is_drawn_for_some_scenes_it_fits(self):
        leads = [forms.render(self.uk, self.scene("compare", seed)).startswith("На початку:")
                 for seed in range(60)]
        self.assertTrue(5 < sum(leads) < 35, sum(leads))
        self.assertFalse(any(forms.render(self.uk, self.scene("get_it", seed)).startswith(
            "На початку:") for seed in range(30)))

    def test_layouts_catches_a_strange_cell(self):
        scene = self.scene("room")
        with mock.patch.object(forms, "row", return_value=["Dragon", "On the moon"]):
            found = validate.layouts(self.en, scene)
        self.assertTrue(any(f.startswith("table: cells say") for f in found), found)

    def test_layout_weights(self):
        drawn = {forms.layout(self.scene(name, seed)) for name in ("share", "false_belief")
                 for seed in range(40)}
        self.assertEqual(drawn, set(forms.LAYOUTS))


class Devices(unittest.TestCase):
    """Language devices (`devices` in grammar.yaml): a long act said twice
    for emphasis, a question the story asks itself after a search that
    failed, a fact said short after its opposite. Each says what the
    plain words say; the questions keep the plain words."""

    @classmethod
    def setUpClass(cls):
        cls.library = Library.load()
        cls.en = Language.load("en")
        cls.uk = Language.load("uk")

    def texts(self, lang, name, seeds=range(24)):
        for seed in seeds:
            scene = generate(self.library, random.Random(seed), name)
            yield lang.render(scene, rng=random.Random(seed))

    def test_said_twice_now_and_then_asked_plainly(self):
        stories = [t.split("\n")[0] for t in self.texts(self.en, "asked_twice")]
        self.assertTrue(any("thought and thought" in s for s in stories))
        self.assertTrue(any("thought for a long time" in s for s in stories))
        for text in self.texts(self.en, "asked_twice"):
            self.assertNotIn("thought and thought", "\n".join(text.split("\n")[1:]))

    def test_asks_itself_once_then_names_who(self):
        asked = 0
        for text in self.texts(self.uk, "heard_lie"):
            story = text.split("\n")[0]
            self.assertLessEqual(story.count("Де ж"), 1)
            if "Де ж" in story:
                asked += 1
                after = story.split("?", 1)[1].split()
                self.assertNotIn(after[0], {"Він", "Вона", "Вони"}, story)
        self.assertGreater(asked, 3)

    def test_no_question_asked_in_what_someone_tells(self):
        """«Я шукав олівець… Де ж був олівець?» is the narrator's
        question in someone's mouth: a talk never asks it."""
        from nsm.__main__ import build
        talks = [item.text for item in build(["talk"], "uk", 400, 99, 5)]
        self.assertTrue(any("Я шукав" in t or "Я шукала" in t for t in talks))
        self.assertFalse([t for t in talks if "Де ж" in t])

    def test_a_fact_said_short_after_its_opposite(self):
        stories = {t.split("\n")[0].split(". ")[0] for t in self.texts(self.uk, "more_here")}
        self.assertIn("Тут було багато людей, а там мало", stories)
        for text in self.texts(self.uk, "more_here"):
            self.assertNotIn("а там мало.", "\n".join(text.split("\n")[1:]))


if __name__ == "__main__":
    unittest.main()
