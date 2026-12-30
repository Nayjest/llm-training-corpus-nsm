"""What later steps can rely on, even when the story asks no question about it."""
import unittest

from nsm.core.contrast import journal
from nsm.core.plan import World
from nsm.core.story import Library


class Knowledge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actions = Library.load().actions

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
