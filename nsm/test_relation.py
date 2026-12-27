"""python -m unittest nsm.test_relation

Relation records (core/relation.py): who was born before whom, and how
people of one family are related. A born answer is checked against every
order of births the facts allow; a kin answer against the whole family
the record was drawn from. The validator reads the facts and questions
back from the text, so a wrong answer, a fact turned round or changed,
or a question of someone the record does not name fails.
"""

from __future__ import annotations

import functools
import itertools
import random
import unittest
from collections import Counter
from dataclasses import replace
from unittest import mock

from nsm import audit, validate
from nsm.core import relation, names
from nsm.core.realize import Language
from nsm.core.relation import Fact, Question, Record

LANGS = tuple(Language.available())
load = functools.cache(Language.load)


def searched(r: Record, q: Question):
    """The answer every order of births the facts allow gives, or None."""
    found = set()
    for born in itertools.permutations(range(len(r.people))):     # born[i]: when i was born
        if all((born[f.a] < born[f.b]) == (f.what == "before") for f in r.facts):
            if q.kind == "earlier":
                found.add(q.a if born[q.a] < born[q.b] else q.b)
            elif q.kind == "was_before":
                found.add(born[q.a] < born[q.b])
            else:
                found.add(born.index(len(r.people) - 1 if q.kind == "last" else 0))
    assert found, "no order is as the record says"
    return found.pop() if len(found) == 1 else None


def told(parent: list, genders: list, facts) -> Record:
    """A record of a family's people, saying these facts of them."""
    people = [2 * i + (genders[i] == "f") for i in range(len(parent))]
    return Record("kin", False, tuple(people), tuple(facts))


class Engine(unittest.TestCase):

    def test_births_joined(self):
        # 0 before 1, 2 after 1, 3 before 1: 0 before 2; who was first, not known
        r = Record("born", False, (0, 1, 2, 3), (Fact(0, 1, "before"), Fact(2, 1, "after"),
                                                 Fact(3, 1, "before")))
        self.assertEqual(relation.answer(r, Question("earlier", 0, 2)), 0)
        self.assertIsNone(relation.answer(r, Question("earlier", 0, 3)))
        self.assertIsNone(relation.answer(r, Question("first")))
        self.assertEqual(relation.answer(r, Question("last")), 2)
        self.assertIs(relation.answer(r, Question("was_before", 2, 3)), False)

    def test_every_born_answer_is_what_every_order_gives(self):
        for r in relation.made():
            if r.kind != "born":
                continue
            asked = [Question(k) for k in ("first", "last")]
            asked += [Question(k, a, b) for k in ("earlier", "was_before")
                      for a, b in itertools.permutations(range(len(r.people)), 2)]
            for q in asked:
                self.assertEqual(relation.answer(r, q), searched(r, q), (r, q))

    def test_a_whole_family_said_tells_every_relation(self):
        # every parent and every brother and sister said: each two of the
        # family related as the family has them, the gender between too
        for i in range(200):
            parent, genders = relation._family(random.Random(i))
            facts = [Fact(parent[c], c, "parent") for c in range(len(parent))
                     if parent[c] is not None]
            facts += [Fact(a, b, "sibling") for a, b in itertools.combinations(range(len(parent)), 2)
                      if relation.related(parent, a, b) == "sibling"]
            r = told(parent, genders, facts)
            self.assertTrue(relation.consistent(r))
            found = relation.kin(r)
            for a, b in itertools.permutations(range(len(parent)), 2):
                truth = relation.related(parent, a, b)
                self.assertEqual(found.get((a, b), (None,))[0], truth, (parent, a, b))
                if truth == "niece":
                    self.assertEqual(found[a, b][1], genders[parent[a]])

    def test_part_of_a_family_tells_only_what_is_so(self):
        for i in range(300):
            rng = random.Random(i)
            parent, genders = relation._family(rng)
            facts = [Fact(parent[c], c, "parent") for c in range(len(parent))
                     if parent[c] is not None]
            facts += [Fact(a, b, "sibling") for a, b in itertools.combinations(range(len(parent)), 2)
                      if relation.related(parent, a, b) == "sibling"]
            r = told(parent, genders, rng.sample(facts, rng.randint(1, len(facts))))
            for (a, b), (what, _) in relation.kin(r).items():
                self.assertEqual(what, relation.related(parent, a, b))

    def test_the_same_mother_alone_is_not_a_brother(self):
        # brothers and sisters have both parents the same; one is not enough
        r = Record("kin", False, (1, 0, 2), (Fact(0, 1, "parent"), Fact(0, 2, "parent")))
        self.assertIsNone(relation.answer(r, Question("kin_ask", 1, 2)))
        r = Record("kin", False, (1, 0, 2), (Fact(0, 1, "parent"), Fact(1, 2, "sibling")))
        self.assertEqual(relation.answer(r, Question("kin_ask", 0, 2)), ("parent", ""))

    def test_what_cannot_be_is_found(self):
        # each the other's mother; two mothers; a son who is a brother;
        # born before oneself
        self.assertFalse(relation.consistent(Record(
            "kin", False, (1, 3), (Fact(0, 1, "parent"), Fact(1, 0, "parent")))))
        self.assertFalse(relation.consistent(Record(
            "kin", False, (1, 3, 0), (Fact(0, 2, "parent"), Fact(1, 2, "parent")))))
        self.assertFalse(relation.consistent(Record(
            "kin", False, (1, 0), (Fact(0, 1, "parent"), Fact(0, 1, "sibling")))))
        self.assertFalse(relation.consistent(Record(
            "born", False, (0, 1, 2), (Fact(0, 1, "before"), Fact(1, 2, "before"),
                                       Fact(0, 2, "after")))))


class Made(unittest.TestCase):

    def test_what_is_made(self):
        made = relation.made()
        self.assertEqual(len(made), 2 * relation.RECORDS + 2 * relation.SHORT_RECORDS)
        self.assertEqual(len(set(made)), len(made))
        self.assertTrue(all(relation.consistent(r) for r in made))
        born = [r for r in made if r.kind == "born"]
        self.assertTrue(30 < sum(r.rule for r in born) / len(born) * 100 < 70)
        self.assertFalse(any(r.rule for r in made if r.kind == "kin"))
        for r in made:
            self.assertEqual(len(r.questions), 3)
            self.assertEqual(len(set(r.people)), len(r.people))
            direct = {frozenset((f.a, f.b)) for f in r.facts}
            for q in r.questions:                  # never what one fact says
                self.assertNotIn(frozenset((q.a, q.b)), direct, r)

    def test_no_fact_is_told_by_the_others(self):
        for r in relation.made():
            if r.kind == "kin":
                for f in r.facts:
                    self.assertFalse(relation._follows(r, f), (r, f))

    def test_short_records_are_decided(self):
        # three people, two facts: a chain of births, a grandparent
        # chain or a parent with two children; every question decided,
        # and no question asks what one fact says
        for r in relation.made():
            if len(r.people) != 3:
                continue
            self.assertEqual(len(r.facts), 2, r)
            for q in r.questions:
                self.assertIsNotNone(relation.answer(r, q), (r, q))

    def test_the_answers_are_even(self):
        # of the full records (four or five people): the short ones are
        # decided by construction, so they would only stack one side
        made = [r for r in relation.made() if len(r.people) > 3]
        given = Counter((q.kind, relation.answer(r, q) is None) for r in made for q in r.questions
                        if q.kind in ("earlier", "first", "last"))
        self.assertEqual(given[("earlier", True)], given[("earlier", False)])
        ends = Counter(relation.answer(r, q) is None for r in made for q in r.questions
                       if q.kind in ("first", "last"))
        self.assertEqual(ends[True], ends[False])
        for kind in ("was_before", "kin_yesno"):
            found = Counter(relation.answer(r, q) for r in made for q in r.questions
                            if q.kind == kind)
            self.assertLessEqual(max(found.values()) - min(found.values()), 2, (kind, found))
        asked = Counter(relation.answer(r, q)[0] for r in made for q in r.questions
                        if q.kind == "kin_ask")
        self.assertEqual(set(asked), set(relation.RELATIONS))
        self.assertLessEqual(max(asked.values()) - min(asked.values()), 3, asked)


class Text(unittest.TestCase):

    def test_the_examples(self):
        uk = load("uk")
        r = Record("born", True, (1, 6, 0, 7),
                   (Fact(0, 1, "before"), Fact(2, 1, "after"), Fact(3, 1, "before")),
                   (Question("earlier", 0, 2), Question("first"), Question("was_before", 3, 2)))
        self.assertEqual(relation.render(uk, r).split("\n"), [
            "Відповідай лише на підставі сказаного: якщо з нього відповідь не випливає, "
            "відповідь — «невідомо».",
            "Оля народилася раніше, ніж Петро. Іван народився пізніше, ніж Петро. "
            "Ганна народилася раніше, ніж Петро.",
            "> Хто народився раніше: Оля чи Іван?", "< Оля.",
            "> Хто з них народився найраніше?", "< Невідомо.",
            "> Чи народилася Ганна раніше, ніж Іван?", "< Так."])
        r = Record("kin", False, (7, 1, 6, 0),
                   (Fact(0, 1, "parent"), Fact(2, 1, "sibling"), Fact(1, 3, "parent")),
                   (Question("kin_ask", 0, 3), Question("kin_ask", 2, 3),
                    Question("kin_yesno", 2, 0, "child")))
        self.assertEqual(relation.render(uk, r).split("\n"), [
            "Ганна — мама Олі. Петро — брат Олі. Оля — мама Івана.",
            "> Ким Ганна доводиться Іванові?", "< Бабусею.",
            "> Ким Петро доводиться Іванові?", "< Дядьком.",
            "> Чи є Петро сином Ганни?", "< Так."])

    def test_a_niece_by_the_one_between(self):
        # Polish: a brother's daughter «bratanica», a sister's «siostrzenica»
        pl, en = load("pl"), load("en")
        by_brother = Record("kin", False, (1, 0, 3), (Fact(0, 1, "sibling"), Fact(1, 2, "parent")),
                            (Question("kin_ask", 2, 0),))
        by_sister = Record("kin", False, (1, 0, 3), (Fact(1, 0, "sibling"), Fact(0, 2, "parent")),
                           (Question("kin_ask", 2, 1),))
        self.assertEqual(relation.render(pl, by_brother).split("\n")[1:],
                         ["> Kim Anna jest dla Marii?", "< Bratanicą."])
        self.assertEqual(relation.render(pl, by_sister).split("\n")[1:],
                         ["> Kim Anna jest dla Jana?", "< Siostrzenicą."])
        self.assertEqual(relation.render(en, by_sister).split("\n")[1:],
                         ["> How is Anna related to John?", "< Anna is John's niece."])

    def test_an_uncle_by_the_one_between(self):
        # Polish: a father's brother «stryj», a mother's «wujek»
        pl, en = load("pl"), load("en")
        facts = (Fact(0, 1, "sibling"), Fact(1, 2, "parent"))
        by_father = Record("kin", False, (0, 2, 3), facts, (Question("kin_ask", 0, 2),))
        by_mother = Record("kin", False, (0, 1, 3), facts, (Question("kin_ask", 0, 2),))
        self.assertEqual(relation.render(pl, by_father).split("\n")[1:],
                         ["> Kim Jan jest dla Anny?", "< Stryjem."])
        self.assertEqual(relation.render(pl, by_mother).split("\n")[1:],
                         ["> Kim Jan jest dla Anny?", "< Wujkiem."])
        self.assertEqual(relation.render(en, by_father).split("\n")[2:],
                         relation.render(en, by_mother).split("\n")[2:])

    def test_each_word_has_its_gender(self):
        # the verb and the relation are the person's gender in every language
        for code in LANGS:
            lang = load(code)
            for i, entry in enumerate(lang.names[:names.PEOPLE]):
                self.assertEqual(entry["gender"], "mf"[i % 2], (code, entry["name"]))

    def test_every_language_says_each_record_once(self):
        for code in LANGS:
            texts = [text for _, text in relation.records(load(code))]
            self.assertEqual(len(set(texts)), len(texts), code)
            self.assertFalse([t for t in texts if "{" in t or "  " in t], code)


class Validator(unittest.TestCase):

    def mutated(self, code: str, change) -> list[str]:
        lang = load(code)
        records = [(r, changed) for r, text in relation.records(lang)
                   for changed in [change(lang, r, text)] if changed != text]
        with mock.patch.object(relation, "records", lambda _: records):
            return validate.kinned(lang)

    def test_a_wrong_answer_is_found(self):
        def wrong(lang, r, text):
            q = r.questions[-1]
            value = relation.answer(r, q)
            other = (not value if isinstance(value, bool) else True if q.kind == "was_before"
                     else None if value is not None else 0)
            lines = text.split("\n")
            lines[-1] = "< " + relation.said(lang, r, q, other)
            return "\n".join(lines)
        for code in LANGS:
            found = self.mutated(code, wrong)
            self.assertEqual(len(found), len(relation.made()), code)
            self.assertTrue(all("what is said gives" in f for f in found), found[:3])

    def test_a_fact_turned_round_is_found(self):
        # born: «before» said as «after»; kin: a mother said as a sister.
        # The record can no longer be, or the answers it gives change
        def changed(r):
            f = r.facts[0]
            what = {"before": "after", "after": "before", "parent": "sibling",
                    "sibling": "parent"}[f.what]
            return replace(r, facts=(replace(f, what=what), *r.facts[1:]))

        def turned(lang, r, text):    # a fact may share its sentence (core/together.py)
            return text.replace(relation.opening(lang, r)[-1],
                                relation.opening(lang, changed(r))[-1], 1)
        uk, expected = load("uk"), 0
        for r in relation.made():
            other = changed(r)
            expected += (1 if not relation.consistent(other) else
                         sum(relation.said(uk, r, q, relation.answer(r, q))
                             != relation.said(uk, other, q, relation.answer(other, q))
                             for q in r.questions))
        found = self.mutated("uk", turned)
        self.assertEqual(len(found), expected)
        self.assertGreater(expected, len(relation.made()) / 2)

    def test_a_question_of_someone_not_named_is_found(self):
        def other(lang, r, text):
            q = next(q for q in r.questions if q.a >= 0)
            stranger = next(i for i in range(names.PEOPLE)
                            if i not in r.people and i % 2 == r.people[q.a] % 2)
            people = tuple(stranger if i == q.a else p for i, p in enumerate(r.people))
            return text.replace(relation.ask(lang, r, q),
                                relation.ask(lang, replace(r, people=people), q))
        found = self.mutated("es", other)
        self.assertEqual(len(found), len(relation.made()))
        self.assertTrue(all("asks of someone not named" in f for f in found), found[:3])

    def test_the_audit_wants_every_form(self):
        lang = load("pl")
        self.assertEqual(audit.relating(lang), [])
        kin = dict(lang.relation["kin"], niece={"m": lang.relation["kin"]["niece"]["m"],
                                                "f": {"via_m": {"ins": "bratanicą"}}})
        self.assertEqual(audit.relating(replace(lang, relation=dict(lang.relation, kin=kin))),
                         ["relation kin niece f via f: no ins"])


if __name__ == "__main__":
    unittest.main()
