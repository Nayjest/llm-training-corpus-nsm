"""A talk draws its own questions. The underlying story can stop after simulation."""
import random
import unittest
from unittest.mock import patch

from nsm.core import story, talk
from nsm.core.realize import Language


class Narrative(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = story.Library.load()

    def test_short_meals_and_taking_food(self):
        def told(code, name, seed):
            scene = story.generate(self.library, random.Random(seed), name)
            return Language.load(code).render(scene, with_questions=False, rng=random.Random(seed))

        self.assertNotIn("Тепер у неї", told("uk", "fetch", 6))
        self.assertIn("Now she had it.", told("en", "fetch", 6))
        self.assertIn("голодна й хотіла пити.", told("uk", "eat_and_drink", 2))
        self.assertIn("hungry and thirsty.", told("en", "eat_and_drink", 2))
        self.assertNotIn("and was hungry and thirsty", told("en", "eat_and_drink", 2))
        self.assertIn("Comió la zanahoria y bebió", told("es", "eat_and_drink", 3))
        self.assertIn("Zjadła marchewkę i wypiła", told("pl", "eat_and_drink", 3))

    def test_same_narrative_and_next_draw_for_every_scenario(self):
        for name in self.library.scenarios:
            with self.subTest(name=name):
                a, b = random.Random(7), random.Random(7)
                full = story.scene_of(self.library, a, [name])
                short = story.narrative_of(self.library, b, [name])
                self.assertEqual(full.props, short.props)
                self.assertEqual(full.first, short.first)
                self.assertEqual(full.since, short.since)
                self.assertEqual(full.pattern, short.pattern)
                self.assertEqual(short.questions, [])
                self.assertEqual(a.getstate(), b.getstate())

    def test_simulation_and_question_selection_reproduce_run(self):
        for name in self.library.scenarios:
            with self.subTest(name=name):
                chain = self.library.chain(name)
                a, b = random.Random(7), random.Random(7)
                full = story.run(self.library, chain, a)
                scene, world, cast = story.simulate(self.library, chain, b)
                candidates = story.question_candidates(self.library, chain[-1], scene, world, cast, b)
                self.assertEqual(story.select_questions(scene, candidates), full.questions)
                self.assertEqual(scene.questions, [])
                self.assertEqual(a.getstate(), b.getstate())

    def test_talk_never_builds_the_story_questions(self):
        with patch.object(story, "question_candidates", side_effect=AssertionError):
            for kind in ("feeling", "apology", "request"):
                with self.subTest(kind=kind):
                    drawn = talk.draw(self.library, random.Random(0), kind=kind)
                    self.assertTrue(drawn.questions)
