"""python -m unittest nsm.test_people

People records (core/people.py): three people's works and ages, or four
people and the languages they speak. The test finds every answer again
its own way: who is the oldest by sorting the ages, who can talk by the
languages two have in common, who can help by trying everyone else. The
validator reads the people back from the text, so a wrong answer, two
ages too close, a question of how old one was when someone older was
born, or help asked for two who can talk fails.
"""

from __future__ import annotations

import functools
import re
import unittest
from collections import Counter
from dataclasses import replace
from unittest import mock

from nsm import audit, validate
from nsm.core import people
from nsm.core.people import Person, Question, Record
from nsm.core.realize import Language

LANGS = ("en", "es", "pl", "uk")
load = functools.cache(Language.load)


def of(kind: str) -> list[Record]:
    return [r for r in people.made() if r.kind == kind]


class Facts(unittest.TestCase):

    def test_ages_and_works(self):
        for r in of("person"):
            ages = sorted(x.age for x in r.people)
            self.assertTrue(all(people.AGES[0] <= a <= people.AGES[1] for a in ages))
            self.assertTrue(all(b - a >= people.APART for a, b in zip(ages, ages[1:])))
            self.assertEqual(len({x.work for x in r.people}), 3)
            for q in r.questions:
                value = people.answer(r, q)
                if q.kind == "oldest":
                    self.assertEqual(r.people[value].age, ages[-1])
                if q.kind == "youngest":
                    self.assertEqual(r.people[value].age, ages[0])
                if q.kind == "born":
                    self.assertGreater(value, 0)
                if q.kind == "older":
                    who, years = value
                    other = q.b if who == q.a else q.a
                    self.assertEqual(r.people[who].age - r.people[other].age, years)
                if q.kind in ("later", "ago"):
                    self.assertEqual(value - r.people[q.a].age, q.n if q.kind == "later" else -q.n)

    def test_languages(self):
        for r in of("speak"):
            p = r.people
            self.assertTrue(all(x.speaks for x in p))
            for q in r.questions:
                value = people.answer(r, q)
                if q.kind == "talk":
                    self.assertEqual(set(value), set(p[q.a].speaks) & set(p[q.b].speaks))
                if q.kind == "who":
                    self.assertTrue(value)
                    self.assertEqual({i for i, x in enumerate(p) if q.what in x.speaks}, set(value))
                if q.kind == "help":
                    self.assertFalse(set(p[q.a].speaks) & set(p[q.b].speaks))
                    can = [c for c in range(4) if c not in (q.a, q.b)
                           and set(p[c].speaks) & set(p[q.a].speaks)
                           and set(p[c].speaks) & set(p[q.b].speaks)]
                    self.assertEqual(tuple(can), value)
                    self.assertEqual(len(can), 1)
            talked = {frozenset((q.a, q.b)) for q in r.questions if q.kind == "talk"}
            helped = {frozenset((q.a, q.b)) for q in r.questions if q.kind == "help"}
            self.assertFalse(talked & helped)

    def test_years_take_the_plural_category(self):
        said = {code: [people.years(load(code), n) for n in (21, 22, 25, 12, 34)] for code in LANGS}
        self.assertEqual(said["uk"], ["21 рік", "22 роки", "25 років", "12 років", "34 роки"])
        self.assertEqual(said["pl"], ["21 lat", "22 lata", "25 lat", "12 lat", "34 lata"])
        self.assertEqual(said["en"][0], "21 years")
        self.assertEqual(said["es"][0], "21 años")

    def test_by_hand(self):
        r = Record("person", (Person(0, 40, "doctor"), Person(1, 30, "cook"), Person(3, 51, "driver")))
        born = Question("born", 0, 1)
        self.assertEqual(people.ask(load("pl"), r, born), "Ile lat miał Jan, kiedy urodziła się Maria?")
        self.assertEqual(people.ask(load("uk"), r, born), "Скільки років було Іванові, коли народилася Оля?")
        self.assertEqual(people.ask(load("en"), r, born), "How old was John when Mary was born?")
        self.assertEqual(people.said(load("uk"), r, born, people.answer(r, born)), "10 років.")
        self.assertEqual(people.opening(load("uk"), r)[0][:27], "Іван — лікар, йому 40 років")
        women = Record("person", (Person(1, 40, "doctor"), Person(3, 30, "cook"), Person(5, 51, "seller")))
        self.assertEqual(people.ask(load("uk"), women, Question("oldest")), "Котра з них найстарша?")
        self.assertEqual(people.ask(load("es"), women, Question("oldest")), "¿Quién de ellas es la mayor?")
        self.assertEqual(people.ask(load("es"), r, Question("oldest")), "¿Quién de ellos es el mayor?")
        job = Question("job", 2)
        self.assertEqual(people.said(load("pl"), women, job, "seller"), "Sprzedawczynią.")
        self.assertEqual(people.said(load("en"), women, job, "seller"), "She is a shopkeeper.")
        speak = Record("speak", (Person(0, speaks=("pl", "en")), Person(1, speaks=("en", "fr"))))
        talk = Question("talk", 0, 1)
        self.assertEqual(people.said(load("es"), speak, talk, people.answer(speak, talk)), "Sí, en inglés.")
        self.assertEqual(people.opening(load("es"), speak)[0],
                         "Juan habla polaco e inglés. María habla inglés y francés.")

    def test_the_docstring_examples_are_records(self):
        texts = {text for _, text in people.records(load("uk"))}
        blocks = re.findall(r"((?:\n    \S.*)+)", people.__doc__.split("\n\nA person")[0])
        self.assertEqual(len(blocks), 2)
        for block in blocks:
            self.assertIn("\n".join(line[4:] for line in block.strip("\n").split("\n")), texts)


class Records(unittest.TestCase):

    def test_kinds_and_balance(self):
        made = people.made()
        self.assertEqual(Counter(r.kind for r in made), {k: people.RECORDS for k in people.KINDS})
        asked = [(r, q) for r in made for q in r.questions]
        talk = Counter(bool(people.answer(r, q)) for r, q in asked if q.kind == "talk")
        self.assertEqual(talk[True], talk[False])
        first = Counter(people.answer(r, q)[0] == q.a for r, q in asked if q.kind == "older")
        self.assertEqual(first[True], first[False])
        for kind in people.ENDS:
            places = Counter(people.answer(r, q) for r, q in asked if q.kind == kind)
            self.assertLessEqual(max(places.values()) - min(places.values()), 1, (kind, places))
        works = Counter(q.what for r, q in asked if q.kind == "does")
        self.assertEqual(set(works), set(people.WORKS))
        self.assertLessEqual(max(works.values()) - min(works.values()), 1, works)
        spoken = Counter(q.what for r, q in asked if q.kind == "who")
        self.assertEqual(set(spoken), set(people.LANGUAGES))
        self.assertEqual(Counter(q.kind for r, q in asked if r.kind == "person"),
                         {k: people.RECORDS // 2 for k in (*people.ENDS, *people.PAIRS,
                                                           *people.WHEN, *people.WORKED)})

    def test_every_language_says_each_record_once(self):
        for code in LANGS:
            texts = [text for _, text in people.records(load(code))]
            self.assertEqual(len(set(texts)), len(texts), code)
            self.assertFalse([t for t in texts if re.search(r"[{}]|  ", t)], code)


class Validator(unittest.TestCase):

    def mutated(self, code: str, change) -> list[str]:
        lang = load(code)
        records = [(r, change(lang, r, text)) for r, text in people.records(lang)]
        with mock.patch.object(people, "records", lambda _: records):
            return validate.peopled(lang)

    def test_the_records_are_clean(self):
        for code in LANGS:
            self.assertEqual(self.mutated(code, lambda lang, r, text: text), [], code)

    def test_a_wrong_answer_is_found(self):
        def wrong(lang, r, text):
            q = next((q for q in r.questions if q.kind in people.WHEN), None)
            if q is None:
                return text
            asked = f"> {people.ask(lang, r, q)}\n< "
            value = people.answer(r, q)
            return text.replace(asked + people.said(lang, r, q, value),
                                asked + people.said(lang, r, q, value + 1))
        for code in LANGS:
            found = self.mutated(code, wrong)
            self.assertEqual(len([f for f in found if "what is said gives" in f]), people.RECORDS, code)

    def test_ages_too_close_are_found(self):
        def close(lang, r, text):
            if r.kind != "person":
                return text
            p = r.people
            age = p[1].age + 1 if p[1].age < people.AGES[1] else p[1].age - 1
            near = replace(r, people=(replace(p[0], age=age),) + p[1:])
            return text.replace(people.opening(lang, r)[0], people.opening(lang, near)[0])
        found = self.mutated("uk", close)
        self.assertEqual(len([f for f in found if "too close" in f]), people.RECORDS)

    def test_help_for_two_who_can_talk_is_found(self):
        def talking(lang, r, text):
            if r.kind != "speak":
                return text
            q = next(q for q in r.questions if q.kind == "help")
            t = next(q for q in r.questions if q.kind == "talk")
            if not people.answer(r, t):
                return text
            return text.replace(people.ask(lang, r, q), people.ask(lang, r, replace(q, a=t.a, b=t.b)))
        found = self.mutated("pl", talking)
        self.assertEqual(len([f for f in found if "not one helper" in f]), people.RECORDS // 2)

    def test_a_question_the_grammar_does_not_ask_is_found(self):
        found = self.mutated("en", lambda lang, r, text: text.replace("> Which of them", "> Who of them"))
        self.assertTrue([f for f in found if "not a question the grammar asks" in f])

    def test_the_audit_wants_every_form(self):
        lang = load("uk")
        self.assertEqual(audit.peopling(lang), [])
        table = lang.people
        broken = replace(lang, people=dict(table, years={"one": "рік", "few": "роки"},
                                           languages={k: v for k, v in table["languages"].items()
                                                      if k != "de"}))
        found = audit.peopling(broken)
        self.assertIn("people years: no many", found)
        self.assertIn("people languages: no de", found)
        works = dict(table["works"], cook={"m": {"nom": "кухар"}, "f": table["works"]["cook"]["f"]})
        broken = replace(lang, people=dict(table, works=works,
                                           by_gender={k: v for k, v in table["by_gender"].items()
                                                      if k != "him"}))
        found = audit.peopling(broken)
        self.assertTrue([f for f in found if f.startswith("people profile: 'him'")], found)
        self.assertTrue([f for f in found if f.startswith("people job_answer: 'ins' for cook, m")], found)


if __name__ == "__main__":
    unittest.main()
