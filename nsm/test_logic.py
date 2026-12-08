"""python -m unittest nsm.test_logic

Logic records (core/logic.py): statements about everyone or some who are
one thing, a fact about each of a few people, and what follows. Every
answer is checked against a search over every world the record allows:
the types of its people, and which types the others have. The validator
reads the statements, the facts and the questions back from the text,
so a wrong answer, a fact turned round or a statement changed fails.
"""

from __future__ import annotations

import functools
import itertools
import unittest
from collections import Counter
from dataclasses import replace
from unittest import mock

from nsm import audit, validate
from nsm.core import logic
from nsm.core.logic import Fact, Question, Record, Says
from nsm.core.realize import Language

LANGS = ("en", "es", "pl", "uk")


@functools.cache
def worlds(r: Record) -> tuple[set[tuple[int, ...]], set[int]]:
    """Every world the record allows: each person of one type, a type
    being the record's predicates true of someone, the others any set of
    types; a world counts if every statement is true in it and each
    predicate is true of someone. What the people may be, and which sets
    of types may be there (as bits)."""
    preds = logic.predicates(r)
    types = range(2 ** len(preds))
    can = [there for there in range(2 ** len(types))
           if all(there & of(r, p) for p in preds) and all(true(r, s, there) for s in r.premises)]
    people, present = set(), set()
    for each in itertools.product(types, repeat=len(r.people)):
        if not all(bool(each[f.who] >> preds.index(f.pred) & 1) == f.yes for f in r.facts):
            continue
        bits = sum(1 << t for t in set(each))          # the others: any types besides
        with_them = [there for there in can if there & bits == bits]
        if with_them:
            people.add(each)
            present.update(with_them)
    return people, present


@functools.cache
def of(r: Record, p: str) -> int:
    """The types with a predicate, as bits."""
    i = logic.predicates(r).index(p)
    return sum(1 << t for t in range(2 ** len(logic.predicates(r))) if t >> i & 1)


def true(r: Record, s: Says, there: int) -> bool:
    """Whether a statement is true of the types there."""
    every = (1 << 2 ** len(logic.predicates(r))) - 1
    both, only = of(r, s.p) & of(r, s.q), of(r, s.p) & (every ^ of(r, s.q))
    return {"all": not there & only, "none": not there & both,
            "some": bool(there & both), "some_not": bool(there & only)}[s.form]


def searched(r: Record, q: Question) -> bool | None:
    """The answer every world the record allows gives, or None."""
    people, present = worlds(r)
    i = logic.predicates(r).index(q.pred) if q.who >= 0 else 0
    found = ({bool(each[q.who] >> i & 1) for each in people} if q.who >= 0
             else {true(r, q.says, there) for there in present})
    assert found, "no world is as the record says"
    return found.pop() if len(found) == 1 else None


class Engine(unittest.TestCase):

    def test_a_syllogism(self):
        # everyone who p q, everyone who q r: everyone who p r; of r, nothing
        r = Record("chain", False, (0, 1), (Says("all", "school", "team"),
                                           Says("all", "team", "dog")),
                   (Fact(0, "school", True), Fact(1, "dog", True)))
        self.assertIs(logic.answer(r, Question(says=Says("all", "school", "dog"))), True)
        self.assertIs(logic.answer(r, Question(says=Says("all", "dog", "school"))), None)
        self.assertIs(logic.answer(r, Question(0, "dog")), True)
        self.assertIs(logic.answer(r, Question(1, "school")), None)

    def test_saying_everyone_says_there_is_someone(self):
        # nobody who p q: then «everyone who p q» is not so, as someone is p
        r = Record("none", False, (0,), (Says("none", "school", "team"),), (Fact(0, "dog", True),))
        self.assertIs(logic.answer(r, Question(says=Says("all", "school", "team"))), False)
        self.assertIs(logic.answer(r, Question(says=Says("none", "team", "school"))), True)
        self.assertIs(logic.answer(r, Question(says=Says("some", "team", "school"))), False)

    def test_what_cannot_be_is_found(self):
        r = Record("all", False, (0,), (Says("all", "school", "team"),),
                   (Fact(0, "school", True), Fact(0, "team", False)))
        self.assertFalse(logic.consistent(r))

    def test_every_answer_is_what_every_world_gives(self):
        for r in logic.made()[::3]:
            asked = [Question(i, p) for i in range(len(r.people)) for p in logic.predicates(r)
                     if p not in {f.pred for f in r.facts if f.who == i}]
            asked += [Question(says=Says(form, p, q)) for form in logic.FORMS
                      for p in logic.predicates(r) for q in logic.predicates(r) if p != q]
            for q in asked:
                self.assertIs(logic.answer(r, q), searched(r, q), (r, q))


class Made(unittest.TestCase):

    def test_what_is_made(self):
        made = logic.made()
        self.assertEqual(len(made), len(logic.KINDS) * logic.RECORDS)
        self.assertEqual(len(set(made)), len(made))
        self.assertTrue(all(logic.consistent(r) for r in made))
        self.assertTrue(30 < sum(r.rule for r in made) / len(made) * 100 < 70)
        for r in made:
            self.assertEqual(len({f.who for f in r.facts}), len(r.people))   # one fact each
            self.assertEqual(len(r.questions), 3)
            for q in r.questions:
                self.assertIs(logic.answer(r, q), searched(r, q), (r, q))

    def test_the_answers_are_even(self):
        # of each kind, to questions of a person and of everyone apart,
        # no answer is given less than a fifth of the time where it can be
        made = logic.made()
        for kind in logic.KINDS:
            for of_person in (True, False):
                given = Counter(logic.answer(r, q) for r in made if r.kind == kind
                                for q in r.questions if (q.who >= 0) == of_person)
                if not given:
                    continue
                for value, n in given.items():
                    self.assertGreater(n, sum(given.values()) / 5, (kind, of_person, given))

    def test_some_is_not_asked_where_all_is_true(self):
        for r in logic.made():
            for q in r.questions:
                if q.who < 0 and q.says.form in logic.EXISTENTIAL:
                    every = "all" if q.says.form == "some" else "none"
                    told = Question(says=Says(every, q.says.p, q.says.q))
                    self.assertIsNot(logic.answer(r, told), True, r)


class Text(unittest.TestCase):

    def test_the_example(self):
        uk = Language.load("uk")
        r = Record("all", True, (0, 1, 2), (Says("all", "school", "team"),),
                   (Fact(0, "school", True), Fact(1, "team", False), Fact(2, "team", True)),
                   (Question(0, "team"), Question(1, "school"), Question(2, "school")))
        self.assertEqual([logic.name(uk, i) for i in r.people], ["Іван", "Оля", "Тарас"])
        self.assertEqual(logic.render(uk, r).split("\n")[1:], [   # «у» between consonants
            "Кожен, хто вчиться в цій школі, грає в цій команді. Іван вчиться в цій школі. "
            "Оля не грає в цій команді. Тарас грає в цій команді.",
            "> Чи грає Іван у цій команді?", "< Так.",
            "> Чи вчиться Оля в цій школі?", "< Ні.",
            "> Чи вчиться Тарас у цій школі?", "< Невідомо."])

    def test_a_question_of_everyone(self):
        en = Language.load("en")
        r = Record("none", False, (0,), (Says("none", "dog", "town"),), (Fact(0, "dog", True),))
        q = Question(says=Says("some_not", "early", "french"))
        self.assertEqual(logic.ask(en, r, q),
                         "Is it true that some of those who get up early do not speak French?")

    def test_every_language_says_each_record_once(self):
        for code in LANGS:
            texts = [text for _, text in logic.records(Language.load(code))]
            self.assertEqual(len(set(texts)), len(texts), code)
            self.assertFalse([t for t in texts if "{" in t or "  " in t], code)


class Validator(unittest.TestCase):

    def mutated(self, code: str, change) -> list[str]:
        lang = Language.load(code)
        records = [(r, change(lang, r, text)) for r, text in logic.records(lang)]
        with mock.patch.object(logic, "records", lambda _: records):
            return validate.reasoned(lang)

    def test_the_records_are_clean(self):
        for code in LANGS:
            self.assertEqual(self.mutated(code, lambda lang, r, text: text), [], code)

    def test_a_wrong_answer_is_found(self):
        def wrong(lang, r, text):
            lines = text.split("\n")
            lines[-1] = "< " + logic.said(lang, not logic.answer(r, r.questions[-1]))
            return "\n".join(lines)
        self.assertEqual(len(self.mutated("pl", wrong)), len(logic.made()))

    def test_a_fact_turned_round_is_found(self):
        # the first fact said the other way: the answers about that person
        # change, or the record can no longer be; where they stay, it is not
        def turned(lang, r, text):
            f = r.facts[0]
            return text.replace(logic.fact(lang, r, f), logic.fact(lang, r, replace(f, yes=not f.yes)))
        found = self.mutated("uk", turned)
        changed = sum(any(logic.answer(r, q) != logic.answer(
            replace(r, facts=(replace(r.facts[0], yes=not r.facts[0].yes), *r.facts[1:])), q)
            for q in r.questions) for r in logic.made())
        self.assertEqual(len(found), changed)
        self.assertGreater(changed, len(logic.made()) / 3)

    def test_a_statement_changed_is_found(self):
        # «everyone» said as «nobody»: what follows changes
        def changed(lang, r, text):
            s = r.premises[0]
            if s.form != "all":
                return text
            return text.replace(lang.fill(logic.statement(lang, s)),
                                lang.fill(logic.statement(lang, replace(s, form="none"))))
        found = self.mutated("es", changed)
        self.assertGreater(len(found), logic.RECORDS)

    def test_a_question_of_someone_not_named_is_found(self):
        def other(lang, r, text):
            q = next(q for q in r.questions if q.who >= 0)
            stranger = next(i for i in range(logic.PEOPLE) if i not in r.people)
            return text.replace(logic.ask(lang, r, q),
                                logic.ask(lang, replace(r, people=(stranger,) * 3), q))
        found = self.mutated("en", other)
        self.assertEqual(len(found), len(logic.made()))
        self.assertTrue(all("asks of what was not said" in f for f in found), found[:3])

    def test_the_audit_wants_every_form(self):
        lang = Language.load("es")
        self.assertEqual(audit.reasoning(lang), [])
        broken = dict(lang.logic, predicates={k: v for k, v in lang.logic["predicates"].items()
                                              if k != "dog"})
        self.assertEqual(audit.reasoning(replace(lang, logic=broken)),
                         ["logic predicates: no dog"])


if __name__ == "__main__":
    unittest.main()
