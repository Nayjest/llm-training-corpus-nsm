"""python -m unittest nsm.test_people

People records (core/people.py): three people's works and ages, four
people and the languages they speak, four people and where two of them
live, one person and the groups they are in, six people and who
manages whom, a couple, when they met, married and had a child, or
three people and their character by their habits. The test finds every answer again its own way: who is the
oldest by sorting the ages, who can talk by the languages two have in
common, who can help by trying everyone else, who manages someone
through others by going down from each; whether two live in one place
by the validator's rules
(facts that each share the place join them, one that parts them with
the rest sharing more), against every way the people can live, for every
three facts that join four people. The validator reads the people back
from the text, so a wrong answer, two ages too close, a question of how
old one was when someone older was born, help asked for two who can
talk, facts that do not join everyone, a question a fact answers, or
two who manage each other fails.
"""

from __future__ import annotations

import functools
import itertools
import re
import unittest
from collections import Counter
from dataclasses import replace
from unittest import mock

from nsm import audit, validate
from nsm.core import people, names
from nsm.core.people import Group, Person, Question, Record, Tie
from nsm.core.realize import Language

LANGS = tuple(Language.available())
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

    def test_where_people_live(self):
        """Every three facts that join four people, of every kind: the
        answer from every way they can live is the answer by the rules."""
        four = tuple(Person(i) for i in range(4))
        pairs = list(itertools.combinations(range(4), 2))
        trees = 0
        for three in itertools.combinations(pairs, 3):
            if len({x for pair in three for x in pair}) < 4 or len(set(three)) < 3:
                continue
            if not validate._lives(Record("place", four, ties=tuple(Tie(*e, "none") for e in three)),
                                   0, 3, -1):
                continue
            trees += 1
            for shared in itertools.product(people.TIES, repeat=3):
                r = Record("place", four, ties=tuple(Tie(*e, s) for e, s in zip(three, shared)))
                for (a, b), place in itertools.product(pairs, people.PLACES):
                    self.assertEqual(people.known(r, a, b, place),
                                     validate._lives(r, a, b, people.PLACES.index(place)), (r, a, b, place))
        self.assertEqual(trees, 16)
        for r in of("place"):
            self.assertEqual(len(r.ties), 3)
            self.assertEqual(len({frozenset((t.a, t.b)) for t in r.ties}), 3)
            self.assertEqual([x for t in r.ties for x in (t.a, t.b)][:2], [0, 1])
            tied = {frozenset((t.a, t.b)) for t in r.ties}
            self.assertEqual(len(r.questions), 3)
            self.assertFalse([q for q in r.questions if frozenset((q.a, q.b)) in tied])

    def test_groups(self):
        for r in of("group"):
            g = r.groups
            self.assertEqual(sorted(x.what for x in g)[-1], "town")
            self.assertEqual(len({x.what for x in g}), 3)
            for x in g:
                self.assertTrue(people.SIZES[x.what][0] <= x.size <= people.SIZES[x.what][1])
                self.assertTrue(people.OLD[x.what][0] <= x.age <= people.OLD[x.what][1])
                self.assertTrue(1 <= x.stayed <= x.age)
            for q in r.questions:
                value = people.answer(r, q)
                if q.kind == "bigger":
                    self.assertNotIn("town", (g[q.a].what, g[q.b].what))
                    self.assertGreaterEqual(abs(g[q.a].size - g[q.b].size), 2)
                    self.assertEqual(g[value].size, max(g[q.a].size, g[q.b].size))
                if q.kind == "earlier":
                    self.assertEqual(g[value].stayed, max(g[q.a].stayed, g[q.b].stayed))
                    self.assertNotEqual(g[q.a].stayed, g[q.b].stayed)
                if q.kind == "besides":
                    self.assertEqual(value + 1, g[q.a].size)
                if q.kind == "existed":
                    self.assertEqual(value, g[q.a].age - g[q.a].stayed)
                    self.assertGreater(value, 0)
                if q.kind == "start":
                    self.assertNotEqual(g[q.a].what, "town")

    def test_bosses(self):
        for r in of("boss"):
            up = r.bosses
            self.assertEqual(len(r.people), people.STAFF)
            self.assertEqual(up.count(-1), 1)
            below = {b: {k for k in range(people.STAFF) if up[k] == b} for b in range(people.STAFF)}

            def under(b):          # everyone b manages, going down
                return set().union(*({k} | under(k) for k in below[b])) if below[b] else set()
            head = up.index(-1)
            self.assertEqual(under(head), set(range(people.STAFF)) - {head})
            self.assertLessEqual(max(map(len, below.values())), people.UNDER)
            self.assertLessEqual(max(len(people.above(r, k)) for k in range(people.STAFF)), people.DEPTH)
            self.assertEqual(sorted(r.told), sorted(b for b in below if below[b]))
            mentioned = list(dict.fromkeys(x for b in r.told for x in (b, *sorted(below[b]))))
            self.assertEqual(mentioned, list(range(people.STAFF)))
            for q in r.questions:
                value = people.answer(r, q)
                if q.kind == "is_above":
                    self.assertEqual(value, q.b in under(q.a))
                    if value:
                        self.assertNotEqual(up[q.b], q.a)
                if q.kind == "above":
                    self.assertEqual(set(value), {b for b in range(people.STAFF) if q.a in under(b)})
                    self.assertEqual(value[0], up[q.a])
                    self.assertGreaterEqual(len(value), 2)
                if q.kind == "same_boss":
                    self.assertEqual(value, up[q.a] == up[q.b])
                    self.assertNotIn(head, (q.a, q.b))
                if q.kind == "manages":
                    self.assertEqual(set(value), below[q.a])
                    self.assertTrue(value)
                if q.kind in ("boss", "head"):
                    self.assertEqual(value, up[q.a] if q.kind == "boss" else head)

    def test_couples(self):
        made = of("couple")
        self.assertEqual(Counter(r.couple.chain for r in made),
                         {True: people.RECORDS // 2, False: people.RECORDS // 2})
        for r in made:
            c, (a, b) = r.couple, r.people
            self.assertEqual({a.gender, b.gender}, {"m", "f"})
            self.assertNotEqual(a.age, b.age)
            self.assertTrue(all(people.MET[0] <= x.age <= people.MET[1] for x in r.people))
            self.assertGreaterEqual(min(c.wed, c.born), 1)
            self.assertNotEqual(c.wed, c.born)
            if c.chain:                    # the birth told from the wedding: after it
                self.assertGreater(c.born, c.wed)
                self.assertFalse(c.child_said)
            kinds = Counter(q.kind for q in r.questions)
            self.assertEqual(kinds["older"], 1)
            self.assertEqual(kinds["age_wed"] + kinds["age_child"], 2 if c.chain else 1)
            # what the facts say is never asked: the years between and the
            # order where the birth is told from the wedding, the years to
            # the birth where it is told from the meeting
            self.assertEqual(set(kinds) - {"older", "age_wed", "age_child"},
                             {"span"} if c.chain else {"between", "first"})
            for q in r.questions:
                value = people.answer(r, q)
                if q.kind == "age_wed":
                    self.assertEqual(value, r.people[q.a].age + c.wed)
                if q.kind == "age_child":
                    self.assertEqual(value, r.people[q.a].age + c.born)
                if q.kind == "span":
                    self.assertEqual(value, c.born)
                if q.kind == "between":
                    self.assertEqual(value, abs(c.born - c.wed))
                if q.kind == "first":
                    self.assertEqual(value, min(("wed", c.wed), ("child", c.born), key=lambda e: e[1])[0])
        asked = [(r, q) for r in made for q in r.questions]
        half = people.RECORDS // 2
        for test, among in ((lambda r, q: people.answer(r, q) == "wed", "first"),
                            (lambda r, q: people.answer(r, q)[0] == q.a, "older"),
                            (lambda r, q: r.people[people.answer(r, q)[0]].gender == "m", "older")):
            split = Counter(test(r, q) for r, q in asked if q.kind == among)
            self.assertLessEqual(abs(split[True] - split[False]), 1, (among, split))
        for split in (Counter(r.people[0].gender for r in made), Counter(r.couple.child for r in made),
                      Counter(r.couple.child_said for r in made if not r.couple.chain)):
            self.assertLessEqual(max(split.values()) - min(split.values()), 1, split)
        events = Counter(q.kind for r, q in asked if q.kind in ("age_wed", "age_child"))
        self.assertEqual(events, {"age_wed": half + half // 2, "age_child": half + half // 2})
        ages = Counter(r.people[q.a].gender for r, q in asked if q.kind in ("age_wed", "age_child"))
        self.assertLessEqual(abs(ages["m"] - ages["f"]), half // 2, ages)

    def test_characters(self):
        made = of("character")
        axes = [people.axis(r.people[0].trait) for r in made]
        self.assertEqual(Counter(axes), {a: people.RECORDS // 2 for a in people.AXES})
        for r in made:
            traits = Counter(x.trait for x in r.people)
            # one axis, both of its traits, two of one told by different habits
            self.assertEqual({people.axis(t) for t in traits}, {people.axis(r.people[0].trait)})
            self.assertEqual(sorted(traits.values()), [1, 2])
            self.assertEqual(len({(x.trait, x.habit) for x in r.people}), 3)
            self.assertEqual(Counter(q.kind for q in r.questions),
                             {"trait": 1, "act": 1, "like": 1, "is_trait": 1})
            by = {q.kind: q for q in r.questions}
            # who is one trait, who does what the other does: all three between them
            self.assertEqual(by["act"].what, people.opposite(by["trait"].what))
            who = people.answer(r, by["trait"]) + people.answer(r, by["act"])
            self.assertEqual(sorted(who), [0, 1, 2])
            self.assertNotEqual(by["like"].a, by["is_trait"].a)
            for q in (by["like"], by["is_trait"]):
                self.assertEqual(people.axis(q.what), people.axis(r.people[q.a].trait))
        asked = [(r, q) for r in made for q in r.questions]
        quarter = people.RECORDS // 4
        self.assertEqual(Counter(q.what for r, q in asked if q.kind == "trait"),
                         {t: quarter for t in people.TRAITS})
        self.assertEqual(Counter(Counter(x.trait for x in r.people).most_common(1)[0][0] for r in made),
                         {t: quarter for t in people.TRAITS})
        for kind, test in (("like", lambda r, q: people.answer(r, q) == q.what),
                           ("is_trait", lambda r, q: people.answer(r, q))):
            split = Counter(test(r, q) for r, q in asked if q.kind == kind)
            self.assertEqual(split[True], split[False], (kind, split))

    def test_a_character_by_hand(self):
        r = Record("character", (Person(0, trait="greedy", habit=1), Person(1, trait="fair"),
                                 Person(3, trait="fair", habit=1)))
        uk = load("uk")
        a, b, c = (names.person(uk, k)["nom"] for k in (0, 1, 3))
        self.assertEqual(people.opening(uk, r), [
            f"Коли люди щось ділять, {a} завжди бере собі найбільшу частину. {b} завжди ділить усе "
            f"порівну, щоб ніхто не отримав менше. Коли люди щось ділять, {c} стежить, щоб кожен "
            "отримав однаково."])
        for q, asked, said in (
                (Question("trait", what="fair"), "Хто з них справедливий?", f"{b} і {c}."),
                (Question("act", what="greedy"), "Хто з них захоче більше, ніж інші?", f"{a}."),
                (Question("like", 1, what="greedy"), f"Яка {b}: жадібна чи справедлива?", "Справедлива."),
                (Question("is_trait", 0, what="fair"), f"Чи справедливий {a}?", "Ні.")):
            self.assertEqual(people.ask(uk, r, q), asked)
            self.assertEqual(people.said(uk, r, q, people.answer(r, q)), uk.fill(said))

    def test_a_couple_by_hand(self):
        r = Record("couple", (Person(0, 26), Person(1, 24)),
                   couple=people.Couple(wed=5, born=2, child="f", child_said=True))
        uk = load("uk")
        name, other = (names.person(uk, k)["nom"] for k in (0, 1))
        self.assertEqual(people.opening(uk, r), [
            f"{name} і {other} познайомилися, коли йому було 26 років, а їй — 24. Через 2 роки "
            "після знайомства в них народилася донька. Через 5 років після знайомства вони одружилися."])
        for q, said in ((Question("first"), "Народження доньки."), (Question("between"), "3 роки."),
                        (Question("age_wed", 1), "29 років."), (Question("age_child", 0), "28 років.")):
            self.assertEqual(people.said(uk, r, q, people.answer(r, q)), said)
        en = load("en")
        chain = replace(r, couple=people.Couple(wed=2, born=5, child="m", chain=True))
        self.assertEqual(people.opening(en, chain)[0].split(". ")[1:],
                         ["They married 2 years after they met",
                          "Their son was born 3 years after the wedding."])
        self.assertEqual(people.ask(en, chain, Question("span")),
                         "How many years passed from when they met to the birth of their son?")
        self.assertEqual(people.said(en, chain, Question("span"), 5), "5 years.")

    def test_places_and_groups_by_hand(self):
        four = tuple(Person(i) for i in (0, 1, 2, 3))
        r = Record("place", four, ties=(Tie(0, 1, "street"), Tie(1, 2, "building"),
                                        Tie(2, 3, "none")))
        self.assertTrue(people.known(r, 0, 2, "street"))
        self.assertFalse(people.known(r, 0, 2, "building"))
        self.assertFalse(people.known(r, 0, 3, "country"))
        r = replace(r, ties=(Tie(0, 1, "town"), Tie(1, 2, "town"), Tie(2, 3, "building")))
        self.assertIsNone(people.known(r, 0, 2, "street"))
        self.assertIsNone(people.known(r, 0, 3, "building"))
        self.assertTrue(people.known(r, 0, 3, "town"))
        self.assertEqual(people.opening(load("uk"), r)[0],
                         "Іван і Оля живуть в одному місті, але на різних вулицях. Оля й Тарас живуть "
                         "в одному місті, але на різних вулицях. Тарас і Марічка живуть в одному будинку.")
        one = Record("group", (Person(1),), (Question("start", 1),),
                     groups=(Group("town", 40_000, 300, 12), Group("choir", 30, 9, 9)))
        en = load("en")
        self.assertEqual(people.opening(en, one)[0],
                         "Mary has lived in the town for 12 years. The town is 300 years old, and "
                         "40,000 people live in it. She has sung in the choir for 9 years. The choir "
                         "is 9 years old, and 30 people sing in it.")
        self.assertEqual(people.render(en, one).split("\n")[1:],
                         ["> Has Mary sung in the choir since it was founded?", "< Yes."])
        self.assertTrue(people.opening(load("pl"), one)[0].startswith(
            "Maria mieszka w mieście od 12 lat. Miasto ma 300 lat i liczy 40 000 osób. Maria śpiewa w chórze"))
        staff = Record("boss", tuple(Person(i) for i in range(6)), (Question("manages", 2),),
                       bosses=(2, 0, -1, 0, 1, 1), told=(2, 0, 1))
        self.assertEqual(people.answer(staff, Question("above", 5)), (1, 0, 2))
        es = load("es")
        self.assertEqual(people.opening(es, staff)[0],
                         "Seis personas trabajan en la misma empresa. Pedro dirige a Juan. Juan dirige "
                         "a María y a Ana. María dirige a Miguel y a Sofía.")
        self.assertEqual(people.render(es, staff).split("\n")[1:],
                         ["> ¿A quién dirige directamente Pedro?", "< A Juan."])

    def test_the_docstring_examples_are_records(self):
        texts = {text for _, text in people.records(load("uk"))}
        blocks = re.findall(r"((?:\n    \S.*)+)", people.__doc__.split("\n\nA person")[0])
        self.assertEqual(len(blocks), 7)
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
        same = Counter(people.answer(r, q) for r, q in asked if q.kind == "same")
        self.assertEqual(set(same), {True, False, None})
        self.assertGreater(min(same.values()), people.RECORDS * 3 // 4, same)
        ties = Counter(t.shared for r in made for t in r.ties)
        self.assertEqual(set(ties), set(people.TIES))
        self.assertLessEqual(max(ties.values()) - min(ties.values()), people.RECORDS // 10, ties)
        for kind in ("place", "boss"):
            self.assertEqual(Counter(r.rule for r in made if r.kind == kind),
                             {True: people.RECORDS // 2, False: people.RECORDS // 2})
        self.assertEqual(Counter(q.kind for r, q in asked if r.kind == "boss"),
                         {**{k: people.RECORDS // 2 for k in (*people.FIRST, *people.CHAIN)},
                          "is_above": people.RECORDS, "same_boss": people.RECORDS})
        wins = Counter(r.groups[people.answer(r, q)].what for r, q in asked if q.kind == "bigger")
        self.assertEqual(wins, {k: people.RECORDS // 3 for k in people.GROUPS[1:]})
        for kind, test in (("bigger", lambda r, q, v: v == q.a), ("earlier", lambda r, q, v: v == q.a),
                           ("earlier", lambda r, q, v: r.groups[v].what == "town"),
                           ("start", lambda r, q, v: v), ("is_above", lambda r, q, v: v),
                           ("same_boss", lambda r, q, v: v)):
            split = Counter(test(r, q, people.answer(r, q)) for r, q in asked if q.kind == kind)
            self.assertEqual(split[True], split[False], (kind, split))

    def test_every_language_says_each_record_once(self):
        for code in LANGS:
            texts = [text for _, text in people.records(load(code))]
            self.assertEqual(len(set(texts)), len(texts), code)
            self.assertFalse([t for t in texts if re.search(r"[{}]|  ", t)], code)


class Validator(unittest.TestCase):

    def mutated(self, code: str, change) -> list[str]:
        lang = load(code)
        records = [(r, changed) for r, text in people.records(lang)
                   for changed in [change(lang, r, text)] if changed != text]
        with mock.patch.object(people, "records", lambda _: records):
            return validate.peopled(lang)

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

    def test_a_wrong_place_group_or_boss_answer_is_found(self):
        def wrong(lang, r, text):
            if r.kind not in ("place", "group", "boss"):
                return text
            q = r.questions[0] if r.kind != "boss" else next(q for q in r.questions
                                                             if q.kind == "is_above")
            value = people.answer(r, q)
            other = {True: False, False: None, None: True}[value] if q.kind in ("same", "start", "is_above") \
                else value + 1 if q.kind in ("besides", "existed") \
                else (q.a if value == q.b else q.b)
            asked = f"> {people.ask(lang, r, q)}\n< "
            return text.replace(asked + people.said(lang, r, q, value),
                                asked + people.said(lang, r, q, other))
        found = self.mutated("es", wrong)
        self.assertEqual(len([f for f in found if "what is said gives" in f]), 3 * people.RECORDS)

    def test_two_who_manage_each_other_are_found(self):
        def looped(lang, r, text):
            if r.kind != "boss":
                return text
            head = r.bosses.index(-1)
            leaf = next(k for k in range(people.STAFF) if not people.managed(r, k))
            loop = replace(r, bosses=tuple(leaf if k == head else b for k, b in enumerate(r.bosses)),
                           told=(*r.told, leaf))
            return text.replace(people.opening(lang, r)[-1], people.opening(lang, loop)[-1])
        found = self.mutated("pl", looped)
        self.assertEqual(len([f for f in found if "not one who manages everyone" in f]), people.RECORDS)

    def test_facts_that_do_not_join_everyone_are_found(self):
        def loose(lang, r, text):
            if r.kind != "place":
                return text
            again = replace(r, ties=(r.ties[0], Tie(2, 3, "none"), r.ties[0]), rule=False)
            return text.replace(people.opening(lang, replace(r, rule=False))[0],
                                people.opening(lang, again)[0])
        found = self.mutated("uk", loose)
        self.assertEqual(len([f for f in found if "do not join" in f]), people.RECORDS)

    def test_a_question_a_fact_answers_is_found(self):
        def told(lang, r, text):
            if r.kind != "place":
                return text
            q, t = r.questions[0], r.ties[0]
            return text.replace(people.ask(lang, r, q), people.ask(lang, r, replace(q, a=t.a, b=t.b)))
        found = self.mutated("en", told)
        self.assertEqual(len([f for f in found if "asks what a fact says" in f]), people.RECORDS)

    def test_a_wrong_couple_answer_or_a_told_one_is_found(self):
        def wrong(lang, r, text):
            if r.kind != "couple":
                return text
            q = next(q for q in r.questions if q.kind in ("span", "between"))
            asked = f"> {people.ask(lang, r, q)}\n< "
            value = people.answer(r, q)
            return text.replace(asked + people.said(lang, r, q, value),
                                asked + people.said(lang, r, q, value + 1))
        found = self.mutated("pl", wrong)
        self.assertEqual(len([f for f in found if "what is said gives" in f]), people.RECORDS)

        def told(lang, r, text):           # the years the text says, asked
            if r.kind != "couple":
                return text
            q = next(q for q in r.questions if q.kind in ("span", "between"))
            again = Question("between" if q.kind == "span" else "span")
            return text.replace(people.ask(lang, r, q), people.ask(lang, r, again))
        found = self.mutated("uk", told)
        self.assertEqual(len([f for f in found if "asks what a fact says" in f]), people.RECORDS)

    def test_a_wrong_trait_or_a_habit_of_another_is_found(self):
        def wrong(lang, r, text):
            if r.kind != "character":
                return text
            q = next(q for q in r.questions if q.kind == "like")
            asked = f"> {people.ask(lang, r, q)}\n< "
            value = people.answer(r, q)
            return text.replace(asked + people.said(lang, r, q, value),
                                asked + people.said(lang, r, q, people.opposite(value)))
        found = self.mutated("es", wrong)
        self.assertEqual(len([f for f in found if "what is said gives" in f]), people.RECORDS)

        def greedy(lang, r, text):         # an honest one who will not share: the axes mixed
            if r.kind != "character" or people.axis(r.people[0].trait) != "truth":
                return text
            again = replace(r, people=(replace(r.people[0], trait="greedy"), *r.people[1:]))
            return text.replace(people.opening(lang, r)[0], people.opening(lang, again)[0])
        found = self.mutated("uk", greedy)
        self.assertEqual(len([f for f in found if "not both traits of one axis" in f]),
                         people.RECORDS // 2)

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
        told = table["character"]
        broken = replace(lang, people=dict(table, character=dict(
            told, traits={k: v for k, v in told["traits"].items() if k != "fair"},
            habits=dict(told["habits"], honest=told["habits"]["honest"][:1]))))
        found = audit.peopling(broken)
        self.assertIn("people character traits: no fair", found)
        self.assertIn("people character habits honest: 2, each with {a[", found)
        choir = {k: v for k, v in table["groups"]["choir"].items() if k != "start"}
        broken = replace(lang, people=dict(table, groups=dict(table["groups"], choir=choir),
                                           ties={k: v for k, v in table["ties"].items() if k != "none"},
                                           persons={"one": "людина"}))
        found = audit.peopling(broken)
        self.assertIn("people groups choir: no start with {a[", found)
        self.assertIn("people ties: no none with {a[ and {b[", found)
        self.assertIn("people persons: no few", found)
        en = load("en")
        found = audit.peopling(replace(en, people=dict(en.people, managed="ins")))
        self.assertIn("people names John: no ins", found)
        self.assertEqual(audit.peopling(replace(en, people={k: v for k, v in en.people.items()
                                                            if k != "same_boss"})),
                         ["people same_boss: missing"])
        by_gender = {k: v for k, v in table["by_gender"].items() if k != "began"}
        found = audit.peopling(replace(lang, people=dict(table, by_gender=by_gender)))
        self.assertTrue([f for f in found if f.startswith("people groups town existed: 'began'")], found)


if __name__ == "__main__":
    unittest.main()
