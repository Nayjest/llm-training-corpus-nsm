"""A talk draws its own questions. The underlying story can stop after simulation."""
import random
import unittest
from unittest.mock import patch

from nsm.core import story, talk


class Narrative(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = story.Library.load()

    def test_same_narrative_and_next_draw_for_every_scenario(self):
        for name in self.library.scenarios:
            with self.subTest(name=name):
                a, b = random.Random(7), random.Random(7)
                full = story.scene_of(self.library, a, [name])
                short = story.scene_of(self.library, b, [name], questions=False)
                self.assertEqual(full.props, short.props)
                self.assertEqual(full.first, short.first)
                self.assertEqual(full.since, short.since)
                self.assertEqual(full.pattern, short.pattern)
                self.assertEqual(short.questions, [])
                self.assertEqual(a.getstate(), b.getstate())

    def test_talk_never_builds_the_story_questions(self):
        with patch.object(story, "_questions", side_effect=AssertionError):
            for kind in ("feeling", "apology", "request"):
                with self.subTest(kind=kind):
                    drawn = talk.draw(self.library, random.Random(0), kind=kind)
                    self.assertTrue(drawn.questions)
