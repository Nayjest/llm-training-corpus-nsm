"""Facts about one subject told in one sentence (core/together.py), in
the records that use it, and read back by the validator."""

import unittest

from nsm.core import geography, logic, measure, relation, together
from nsm.core.realize import Language

LANGS = tuple(Language.available())


class Together(unittest.TestCase):
    def test_a_subject_is_named_once(self):
        items = [together.Told("a1", "A", "x"), together.Told("b1", "B", "x"),
                 together.Told("a2", "A", "y", sign=False)]
        said = together.sentences(items, lambda fs: "A " + "+".join(fs) if fs[0][0] == "a"
                                  else "B " + "+".join(fs), lambda fs: "+".join(fs),
                                  {"and": "{a} and {b}", "but": "{a} but {b}"})
        self.assertEqual(said, ["A a1 but a2", "B b1"])

    def test_without_joins_each_fact_is_its_own_sentence(self):
        items = [together.Told("a1", "A", "x"), together.Told("a2", "A", "y")]
        self.assertEqual(together.sentences(items, lambda fs: fs[0], lambda fs: fs[0], None),
                         ["a1", "a2"])

    def test_measure_says_a_thing_once(self):
        uk = Language.load("uk")
        facts = (measure.Fact("heavy", "chair", "book"), measure.Fact("light", "chair", "bed"))
        self.assertEqual(measure.told(uk, facts), "Стілець важчий за книжку, але легший за ліжко.")

    def test_geography_says_a_city_once(self):
        en = Language.load("en")
        facts = (geography.Fact("direction", "rome", "seoul", "north"),
                 geography.Fact("direction", "rome", "london", "south"))
        self.assertEqual(geography.facts_line(en, facts), "Rome lies north of Seoul and south of London.")

    def test_geography_names_the_countries_of_one_language_together(self):
        facts = (geography.Fact("speaks", "spain", "spanish"), geography.Fact("speaks", "cuba", "spanish"),
                 geography.Fact("speaks", "egypt", "arabic"))
        self.assertEqual(geography.facts_line(Language.load("uk"), facts),
                         "В Іспанії та на Кубі говорять іспанською. В Єгипті говорять арабською.")
        self.assertEqual(geography.facts_line(Language.load("en"), facts),
                         "In Spain and in Cuba people speak Spanish. In Egypt people speak Arabic.")

    def test_relation_lists_the_people_of_one_verb(self):
        for code in LANGS:
            lang = Language.load(code)
            r = relation.Record("born", False, (0, 2, 4, 6), (
                relation.Fact(0, 1, "after"), relation.Fact(0, 2, "before"),
                relation.Fact(0, 3, "before")))
            line = relation.opening(lang, r)[-1]
            self.assertEqual(line.count("."), 1, line)
            self.assertEqual(line.count(relation.person(lang, 0)["nom"]), 1, line)

    def test_a_persons_facts_are_joined(self):
        uk = Language.load("uk")
        r = logic.Record("", False, (0, 1), (), ())
        facts = (logic.Fact(0, "read", True), logic.Fact(1, "read", False),
                 logic.Fact(0, "early", False))
        said = logic.facts_said(uk, r, facts)
        self.assertEqual(len(said), 2)
        self.assertIn(", але не встає рано.", said[0])

    def test_a_joined_sentence_is_read_back(self):
        for code in LANGS:
            lang = Language.load(code)
            facts = [measure.Fact(w, a, b) for d, order in measure.ORDERS.items()
                     for w in (d, measure.LESS[d]) for a in order for b in order if a != b]
            known = {measure.said_together(lang, [f]): f for f in facts}
            told = [measure.Fact("heavy", "chair", "book"), measure.Fact("light", "chair", "bed")]
            text = measure.said_together(lang, told)
            read = together.read(text, known, lambda fs: measure.said_together(lang, fs),
                                 lambda f: f.a, most=2)
            self.assertEqual(read, told, code)
            self.assertIsNone(together.read(text[:-1] + " " + text.split()[0] + ".", known,
                                            lambda fs: measure.said_together(lang, fs),
                                            lambda f: f.a, most=2))


if __name__ == "__main__":
    unittest.main()
