"""What later steps can rely on, even when the story asks no question about it."""
from dataclasses import replace
import random
import unittest
from unittest.mock import patch

from nsm import validate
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

    def test_a_move_changes_only_the_belief_about_that_item(self):
        for name, action, pred in [("took_one_of_two", "take_from_place", "think_where"),
                                   ("moved_one_of_two", "move_spot", "think_spot")]:
            combinations = set()
            for seed in range(128):
                scene = story.generate(self.library, random.Random(seed), name)
                move, = [p for p in scene.props if p.action == action]
                thought, = [p for p in scene.props if p.pred == pred]
                if action == "take_from_place":
                    self.assertEqual(scene.props[-1].action, "leave")
                    self.assertEqual(scene.props[-1].arg("agent"), move.arg("agent"))
                item = thought.arg("patient")
                combinations.add((move.arg("patient").key, item.key))
                question, = [q for q in scene.questions if q.kind is story.Ask.YESNO
                             and q.about.args.get("theme") == item
                             and q.about.args.get("place") == thought.arg("place")
                             and q.about.rel == thought.rel]
                self.assertEqual(question.yes, move.arg("patient") != item)
                self.assertEqual(validate.spaces(scene, self.actions), [])
            self.assertEqual(combinations, {(x, y) for x in "XY" for y in "XY"})

    def test_meal_preparation_does_not_satisfy_hunger(self):
        for name, person, before, meal in (("fetch", "B", "take", "eat"),
                                           ("wash_rule", "A", "wash_by_rule", "eat_clean")):
            outcomes = set()
            for seed in range(32):
                scene, world, _ = story.simulate(self.library, self.library.chain(name),
                                                  random.Random(seed))
                actions = [p.action for p in scene.props if p.action]
                self.assertIn(before, actions)
                self.assertEqual(world.holds(("hungry", person)), meal not in actions)
                self.assertEqual(world.holds(("at", "X", person)), meal not in actions)
                outcomes.add(meal in actions)
            self.assertEqual(outcomes, {True, False})

    def test_eating_and_drinking_resolve_separate_needs(self):
        outcomes = set()
        for seed in range(48):
            scene, world, _ = story.simulate(self.library, self.library.chain("eat_and_drink"),
                                              random.Random(seed))
            actions = {p.action for p in scene.props}
            hungry, thirsty = world.holds(("hungry", "A")), world.holds(("thirsty", "A"))
            self.assertEqual(hungry, "eat_full" not in actions)
            self.assertEqual(thirsty, "drink" not in actions)
            outcomes.add((hungry, thirsty))
        self.assertEqual(outcomes, {(True, False), (False, True), (False, False)})

    def test_a_meal_keeps_its_only_question(self):
        # A single action has no "what happened next" to fall back on.
        with patch.object(story, "SETTLED", 0):
            for seed in range(48):
                scene = story.generate(self.library, random.Random(seed), "eat_and_drink")
                self.assertTrue(scene.questions, seed)
                if sum(bool(p.action) for p in scene.props) == 1:
                    self.assertEqual(scene.questions[0].kind, story.Ask.YESNO, seed)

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
