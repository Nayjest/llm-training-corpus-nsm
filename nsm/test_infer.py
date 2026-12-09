"""Tests for core/infer.py and the domains in core/facts/."""

import unittest

from nsm.core import geography, infer, measure, relation, science
from nsm.core.infer import Rules

ORDER = Rules(inverse={"before": "after", "after": "before"},
              transitive=frozenset({"before", "after"}), compose=(),
              asymmetric=frozenset({"before", "after"}), opposite={})


class Closure(unittest.TestCase):

    def test_inverse_and_transitive(self):
        known = infer.closure([("before", 1, 2), ("after", 3, 2)], ORDER)
        self.assertIs(infer.holds(known, "before", 1, 3), True)
        self.assertIs(infer.holds(known, "after", 3, 1), True)
        self.assertNotIn(("before", 1, 1), known)

    def test_asymmetric_gives_no(self):
        known = infer.closure([("before", 1, 2), ("before", 2, 3)], ORDER)
        self.assertIs(infer.holds(known, "before", 3, 1), False)
        self.assertIsNone(infer.holds(known, "before", 1, 4))

    def test_a_cycle_is_a_contradiction(self):
        known = infer.closure([("before", 1, 2), ("before", 2, 3), ("before", 3, 1)], ORDER)
        self.assertTrue(infer.contradictions(known))
        self.assertFalse(infer.contradictions(
            infer.closure([("before", 1, 2), ("before", 2, 3)], ORDER)))

    def test_compose(self):
        rules = Rules(inverse={}, transitive=frozenset(),
                      compose=(("capital", "continent", "continent"),),
                      asymmetric=frozenset(), opposite={})
        known = infer.closure([("capital", "kyiv", "ukraine"), ("continent", "ukraine", "europe")],
                              rules)
        self.assertEqual(infer.values(known, "continent", "kyiv"), ["europe"])
        self.assertEqual(infer.subjects(known, "capital", "ukraine"), ["kyiv"])

    def test_opposite_values_give_no(self):
        rules = Rules(inverse={}, transitive=frozenset(), compose=(),
                      asymmetric=frozenset(), opposite={"does": {"floats": "sinks",
                                                                 "sinks": "floats"}})
        known = infer.closure([("does", "wood", "floats")], rules)
        self.assertIs(infer.holds(known, "does", "wood", "sinks"), False)
        self.assertIsNone(infer.holds(known, "does", "wood", "breaks"))

    def test_one(self):
        self.assertEqual(infer.one(["a"]), "a")
        self.assertIsNone(infer.one([]))
        self.assertIsNone(infer.one(["a", "b"]))


class Domains(unittest.TestCase):

    def test_rules_name_their_relations_both_ways(self):
        for name in ("geography", "science", "measure", "relation"):
            rules = infer.rules(name)
            for r, s in rules.inverse.items():
                self.assertEqual(rules.inverse.get(s), r, (name, r))

    def test_geography_world_is_whole(self):
        g = geography
        self.assertEqual(set(g.CAPITAL), set(g.CONTINENT))
        self.assertEqual(set(g.CAPITAL), set(g.LANGUAGE))
        self.assertEqual(set(g.CAPITAL.values()), set(g.COORDS))
        self.assertTrue(all(city in g.COORDS for city, _ in g.RIVERS.values()))
        self.assertLessEqual(g.CAPITALS_MANY, set(g.RIVERS))

    def test_geography_follows_through_the_country(self):
        g = geography
        facts = (g.Fact("capital", "warsaw", "poland"), g.Fact("continent", "poland", "europe"),
                 g.Fact("river", "vistula", "warsaw", "baltic"),
                 g.Fact("direction", "warsaw", "cairo", "west"),
                 g.Fact("direction", "paris", "warsaw", "west"))
        self.assertEqual(g.answer(facts, g.Question("continent", "warsaw")), "europe")
        self.assertIs(g.answer(facts, g.Question("in_continent", "warsaw", "asia")), False)
        self.assertIsNone(g.answer(facts, g.Question("language", "warsaw")))
        self.assertEqual(g.answer(facts, g.Question("through", "vistula")), "poland")
        self.assertEqual(g.answer(facts, g.Question("which_river", "warsaw")), "vistula")
        self.assertIs(g.answer(facts, g.Question("direction", "cairo", "paris", "east")), True)
        self.assertIs(g.answer(facts, g.Question("direction", "paris", "cairo", "east")), False)
        self.assertTrue(all(g.true(f) for f in facts))
        self.assertFalse(g.true(g.Fact("direction", "cairo", "warsaw", "north")))

    def test_science_world_is_whole(self):
        s = science
        self.assertFalse(set(s.ALIVE) & set(s.NOT_ALIVE))
        self.assertLessEqual(set(s.MADE_OF.values()), set(s.BEHAVES))

    def test_science_follows_from_kind_and_material(self):
        s = science
        facts = (s.Fact("alive", "cat"), s.Fact("not_alive", "ball"), s.Fact("trait", what="grow"),
                 s.Fact("made_of", "key", "metal"), s.Fact("behaves", what="metal"))
        self.assertIs(s.holds(facts, "cat", "grow"), True)
        self.assertIs(s.holds(facts, "ball", "grow"), False)
        self.assertIsNone(s.holds(facts, "cat", "water"))
        self.assertIs(s.holds(facts, "key", "sinks"), True)
        self.assertIs(s.holds(facts, "key", "floats"), False)

    def test_measure_world_is_whole(self):
        self.assertEqual(set(measure.LESS), set(measure.ORDERS))
        for order in measure.ORDERS.values():
            self.assertEqual(len(set(order)), len(order))

    def test_measure_goes_on_from_one_to_the_next(self):
        m = measure
        facts = (m.Fact("heavy", "bed", "table"), m.Fact("light", "book", "table"))
        self.assertIs(m.holds(facts, "heavy", "bed", "book"), True)
        self.assertIs(m.holds(facts, "light", "bed", "book"), False)
        self.assertIsNone(m.holds(facts, "long", "bed", "book"))

    def test_relation_kin_is_composed(self):
        r = relation.Record("kin", False, (1, 0, 3, 2), (
            relation.Fact(0, 1, "parent"), relation.Fact(2, 1, "sibling"),
            relation.Fact(1, 3, "parent")))
        self.assertEqual(relation.relations(r, 0, 3), [("grandparent", "")])
        self.assertEqual(relation.relations(r, 2, 3), [("aunt", relation.gender(0))])
        self.assertEqual(relation.relations(r, 3, 2), [("niece", relation.gender(0))])
        self.assertEqual(relation.relations(r, 0, 2), [("parent", "")])


if __name__ == "__main__":
    unittest.main()
