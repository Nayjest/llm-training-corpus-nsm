"""What later steps can rely on, even when the story asks no question about it."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from nsm.core import story
from nsm.core.contrast import journal
from nsm.core.plan import World
from nsm.core.story import Library


class Knowledge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = Library.load()
        cls.actions = cls.library.actions

    def test_no_contradiction_at_any_moment_in_the_packs(self):
        # _note sees the current facts at each part's opening and after every
        # action. Scene.since retains old facts even after they cease to hold.
        note = story._note

        def check(scene, world, now):
            for pred, *args in world.facts:
                if pred == "near":
                    self.assertNotIn(("far", *args), world.facts, f"moment {now}")
                    self.assertNotIn(("away", *args), world.facts, f"moment {now}")
                if pred == "knows_where":
                    self.assertNotIn(("not_knows", *args), world.facts, f"moment {now}")
            note(scene, world, now)

        with patch.object(story, "_note", check):
            for name in self.library.scenarios:
                for i in range(10):
                    with self.subTest(scenario=name, draw=i):
                        story.generate(self.library, story.seeded(0, name, i), name)

    def test_a_sequel_cannot_bring_an_absent_mover_back(self):
        parent, sequel = journal.chain("moved_resolved")
        scene = story.run(self.library, [parent, sequel], story.seeded(0))
        self.assertIn("tell_where", [p.action for p in scene.props])
        # B leaves after moving the object. Knowing where it is no longer
        # suffices to explain its location to A.
        leave = dict(action="leave", agent="B", place="H")
        gone = replace(parent, steps=[*parent.steps, leave])
        scene = story.run(self.library, [gone, sequel], story.seeded(0))
        self.assertIn(("away", "B"), scene.since)
        self.assertNotIn("tell_where", [p.action for p in scene.props])

    def test_hide_and_find_replace_each_others_knowledge(self):
        for find in ("find", "find_lost"):
            with self.subTest(find=find):
                world = World({("at", "X", "A"), ("near", "A"), ("near", "B"),
                               ("wants", "B", "X"), ("knows_where", "B", "X"),
                               ("not_knows", "A", "X")})
                seeker = dict(agent="B", patient="X")
                speaker = dict(agent="A", addressee="B", theme="X")

                def step(name, **roles):
                    self.assertTrue(world.can(self.actions[name], roles))
                    world.apply(self.actions[name], roles)

                step("hide", agent="A", patient="X", other="B")
                self.assertNotIn(("not_knows", "A", "X"), world.facts)
                self.assertNotIn(("knows_where", "B", "X"), world.facts)
                self.assertTrue(world.can(self.actions["tell_where"], speaker))
                step("search", **seeker)
                step(find, **seeker)
                self.assertIn(("knows_where", "B", "X"), world.facts)
                self.assertNotIn(("not_knows", "B", "X"), world.facts)
                self.assertFalse(world.can(self.actions["tell_where"], speaker))

    def test_only_the_person_who_took_it_can_explain(self):
        taken, stayed = journal.scenes("false_belief_resolved", 0)
        take = next(p for p in taken.props if p.action == "take_from_place")
        self.assertEqual(taken.since[("near", "B")], take.moment)
        self.assertIn(("far", "B"), stayed.since)
        self.assertNotIn(("near", "B"), stayed.since)
        self.assertIn("tell_where", [p.action for p in taken.props])
        self.assertNotIn("tell_where", [p.action for p in stayed.props])
