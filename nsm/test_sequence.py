"""python -m unittest nsm.test_sequence

Sequence records (core/sequence.py): numbers, letters or symbols by one
rule. A rule of numbers is found by a search over every rule the records
know; the test finds it again by algebra, family by family, with no
bounds, so no rule outside the search gives the numbers too. The
validator reads the list and the questions back from the text, so a
wrong answer, a number changed, a broken number mended or a question of
another kind fails.
"""

from __future__ import annotations

import functools
import unittest
from collections import Counter
from dataclasses import replace
from math import isqrt
from unittest import mock

from nsm import audit, validate
from nsm.core import sequence
from nsm.core.realize import Language
from nsm.core.sequence import Question, Record

LANGS = tuple(Language.available())
load = functools.cache(Language.load)


def algebra(shown: tuple[int, ...]) -> set[tuple]:
    """Every rule of the eight families that gives these numbers, found
    from the numbers themselves, with no bounds on the rule's numbers."""
    t, found = shown, set()
    steps = [b - a for a, b in zip(t, t[1:])]
    if len(set(steps)) == 1 and steps[0]:
        found.add(("add", t[0], steps[0]) if steps[0] > 0 else ("sub", t[0], -steps[0]))
    for k, family in ((2, "double"), (3, "triple")):
        if t[0] > 0 and all(b == k * a for a, b in zip(t, t[1:])):
            found.add((family, t[0]))
    if steps[0] >= 1 and all(b - a == 1 for a, b in zip(steps, steps[1:])):
        found.add(("growing", t[0], steps[0]))
    n = isqrt(t[0])
    if n >= 1 and all(x == (n + i) ** 2 for i, x in enumerate(t)):
        found.add(("squares", n))
    if all(t[i] == t[i - 1] + t[i - 2] for i in range(2, len(t))):
        found.add(("sum2", t[0], t[1]))
    if (steps[0] != steps[1] and min(steps) >= 1
            and all(s == steps[i % 2] for i, s in enumerate(steps))):
        found.add(("alternate", t[0], steps[0], steps[1]))
    return found


class Engine(unittest.TestCase):

    def test_each_family(self):
        self.assertEqual(sequence.terms(("add", 3, 4), 5), (3, 7, 11, 15, 19))
        self.assertEqual(sequence.terms(("sub", 50, 6), 4), (50, 44, 38, 32))
        self.assertEqual(sequence.terms(("double", 3), 4), (3, 6, 12, 24))
        self.assertEqual(sequence.terms(("triple", 2), 4), (2, 6, 18, 54))
        self.assertEqual(sequence.terms(("growing", 5, 2), 5), (5, 7, 10, 14, 19))
        self.assertEqual(sequence.terms(("squares", 3), 4), (9, 16, 25, 36))
        self.assertEqual(sequence.terms(("sum2", 2, 3), 6), (2, 3, 5, 8, 13, 21))
        self.assertEqual(sequence.terms(("alternate", 1, 2, 5), 6), (1, 3, 8, 10, 15, 17))

    def test_before_the_first(self):
        # by the rule's own step going back, a whole number not below 0
        self.assertEqual(sequence.before(("add", 3, 4)), None)
        self.assertEqual(sequence.before(("sub", 50, 6)), 56)
        self.assertEqual(sequence.before(("double", 6)), 3)
        self.assertEqual(sequence.before(("triple", 2)), None)
        self.assertEqual(sequence.before(("growing", 5, 2)), 4)
        self.assertEqual(sequence.before(("squares", 1)), None)
        self.assertEqual(sequence.before(("sum2", 2, 3)), 1)
        self.assertEqual(sequence.before(("alternate", 7, 2, 5)), 2)

    def test_every_rule_is_in_bounds(self):
        for rule in sequence.known():
            self.assertTrue(all(0 <= t < sequence.BELOW for t in sequence.terms(rule, 6)), rule)

    def test_the_search_finds_what_algebra_finds(self):
        # the numbers a record shows: one rule by search, the same one by
        # algebra, and no other of any size; a broken one mended likewise
        for r in sequence.made():
            if r.kind == "numbers":
                self.assertEqual(algebra(r.shown), {sequence.found(r)}, r)
            elif r.kind == "breaks":
                rule, place = sequence.found(r)
                mended = sequence.terms(rule, len(r.shown))
                self.assertEqual(algebra(mended), {rule}, r)
                self.assertEqual(algebra(r.shown), set(), r)
                self.assertEqual(sum(a != b for a, b in zip(mended, r.shown)), 1)

    def test_a_broken_number_is_found_at_any_place(self):
        r = Record("breaks", (2, 4, 8, 15, 32, 64))
        self.assertEqual(sequence.found(r), (("double", 2), 3))
        r = Record("breaks", (12, 10, 19, 29, 48, 77))
        self.assertEqual(sequence.found(r), (("sum2", 9, 10), 0))
        # growing by 1, 2, 3… with the third broken, or adding 1 and 4 in
        # turn with the last: no one place
        self.assertEqual({p for _, p in sequence.mended((0, 1, 5, 6, 10, 15))}, {2, 5})
        self.assertIsNone(sequence.found(Record("breaks", (0, 1, 5, 6, 10, 15))))

    def test_letters_and_symbols(self):
        self.assertEqual(sequence.step((3, 5, 7, 9, 11)), 2)
        self.assertIsNone(sequence.step((3, 5, 7, 10, 11)))
        self.assertEqual(sequence.period((0, 1, 1, 0, 1, 1, 0)), 3)
        self.assertIsNone(sequence.period((0, 1, 1, 0, 1)))


class Made(unittest.TestCase):

    def test_what_is_made(self):
        made = sequence.made()
        self.assertEqual(len(made), sum(sequence.RECORDS.values()))
        for kind in sequence.KINDS:
            shown = [r.shown for r in made if r.kind == kind]
            self.assertEqual(len(set(shown)), len(shown), kind)
        for r in made:
            self.assertIsNotNone(sequence.found(r), r)
            self.assertEqual(len(r.questions), 3)
            for q in r.questions:
                value = sequence.answer(r, q, 26)
                self.assertIsNotNone(value, (r, q))
                if r.kind in ("numbers", "breaks") and q.kind != "rule":
                    self.assertTrue(0 <= value < sequence.BELOW, (r, q))
                if q.kind == "at":
                    self.assertGreater(q.place, len(r.shown) + 1)

    def test_the_draws_are_even(self):
        made = sequence.made()
        family = Counter(sequence.found(r)[0][0] for r in made if r.kind == "breaks")
        self.assertLessEqual(max(family.values()) - min(family.values()), 1, family)
        place = Counter(sequence.found(r)[1] for r in made if r.kind == "breaks")
        self.assertEqual(set(place.values()), {sequence.RECORDS["breaks"] // 6}, place)
        family = Counter(sequence.found(r)[0] for r in made if r.kind == "numbers")
        # a family with few lists of five below 1,000 gives them all (tripling
        # two, squares twelve); the rest come in turn
        pools = {f: len(sequence._pool(f)) for f in family}
        whole = {f for f in family if family[f] == pools[f]}
        self.assertEqual(family["triple"], 2)
        rest = [family[f] for f in family if f not in whole]
        self.assertLessEqual(max(rest) - min(rest), 1, family)
        self.assertTrue(all(family[f] <= min(rest) for f in whole), family)
        third = Counter(r.questions[1].kind for r in made if r.kind == "numbers")
        self.assertLessEqual(abs(third["at"] - third["before"]), 2, third)
        step = Counter(sequence.found(r) for r in made if r.kind == "letters")
        self.assertEqual(set(step), {1, 2, 3, -1, -2, -3})
        self.assertLessEqual(max(step.values()) - min(step.values()), 3, step)
        unit = Counter(len(sequence.found(r)) for r in made if r.kind == "pattern")
        self.assertEqual(set(unit.values()), {sequence.RECORDS["pattern"] // 3}, unit)

    def test_every_alphabet_is_drawn_to_its_end(self):
        for code in LANGS:
            size = len(load(code).words["alphabet"])
            letters = {i for r in sequence.made(size) if r.kind == "letters" for i in r.shown}
            self.assertGreaterEqual(max(letters), size - 3, code)


class Text(unittest.TestCase):

    def test_the_examples(self):
        uk = load("uk")
        r = Record("numbers", (3, 7, 11, 15, 19),
                   (Question("next"), Question("at", 8), Question("rule")))
        self.assertEqual(sequence.render(uk, r).split("\n"), [
            "Числа йдуть за одним правилом: 3, 7, 11, 15, 19.",
            "> Яке число буде наступним?", "< 23.",
            "> Яке число буде на 8-му місці?", "< 31.",
            "> За яким правилом ідуть ці числа?",
            "< Кожне наступне число на 4 більше за попереднє."])
        r = Record("breaks", (2, 4, 8, 15, 32, 64),
                   (Question("odd"), Question("fixed"), Question("rule")))
        self.assertEqual(sequence.render(uk, r).split("\n"), [
            "Ці числа мали йти за одним правилом, але одне з них записане неправильно: "
            "2, 4, 8, 15, 32, 64.",
            "> Яке число не відповідає правилу?", "< 15.",
            "> Яким мало бути це число?", "< 16.",
            "> За яким правилом мали йти ці числа?",
            "< Кожне наступне число вдвічі більше за попереднє."])

    def test_letters_of_each_alphabet(self):
        # Spanish «ñ» and Ukrainian «ґ» have their places
        es, uk = load("es"), load("uk")
        r = Record("letters", (10, 11, 12, 13, 14), (Question("next"), Question("rule")))
        self.assertEqual(sequence.render(es, r).split("\n"), [
            "Estas letras siguen una regla: K, L, M, N, Ñ.", "> ¿Qué letra viene después?",
            "< O.", "> ¿Qué regla siguen estas letras?",
            "< Cada letra va en el alfabeto justo después de la anterior."])
        r = Record("letters", (7, 5, 3, 1))
        self.assertEqual(sequence.render(uk, r).split("\n")[0],
                         "Літери йдуть за одним правилом: Є, Д, Г, Б.")

    def test_a_pattern(self):
        en = load("en")
        r = Record("pattern", (0, 1, 1, 0, 1, 1, 0),
                   (Question("next"), Question("at", 20), Question("rule")))
        self.assertEqual(sequence.render(en, r).split("\n"), [
            "These symbols follow one rule: ○ ● ● ○ ● ● ○.", "> Which symbol comes next?",
            "< ●.", "> Which symbol will be at position 20?", "< ●.",
            "> What rule do these symbols follow?",
            "< The symbols repeat in groups of 3: ○ ● ●."])

    def test_every_language_says_each_record_once(self):
        for code in LANGS:
            texts = [text for _, text in sequence.records(load(code))]
            self.assertEqual(len(set(texts)), len(texts), code)
            self.assertFalse([t for t in texts if "{" in t or "  " in t], code)


class Validator(unittest.TestCase):

    def mutated(self, code: str, change) -> list[str]:
        lang = load(code)
        records = [(r, changed) for r, text in sequence.records(lang)
                   for changed in [change(lang, r, text)] if changed != text]
        with mock.patch.object(sequence, "records", lambda _: records):
            return validate.ruled(lang)

    def test_a_wrong_answer_is_found(self):
        def wrong(lang, r, text):
            q = r.questions[0]
            value = sequence.answer(r, q, len(lang.words["alphabet"]))
            other = (value + 1 if r.kind in ("numbers", "breaks")
                     else (value + 1) % (len(sequence.SIGNS) if r.kind == "pattern"
                                         else len(lang.words["alphabet"])))
            lines = text.split("\n")
            lines[2] = f"< {sequence.said(lang, r, q, other)}"
            return "\n".join(lines)
        for code in LANGS:
            found = self.mutated(code, wrong)
            self.assertEqual(len(found), len(sequence.made()), code)

    def test_a_number_changed_is_found(self):
        def changed(lang, r, text):
            if r.kind != "numbers":
                return text
            return text.replace(sequence.listed(lang, r), sequence.listed(
                lang, replace(r, shown=(r.shown[0], r.shown[1] + 1, *r.shown[2:]))), 1)
        # a number one more: no rule the records know gives the list
        found = self.mutated("pl", changed)
        self.assertEqual(len(found), sequence.RECORDS["numbers"])
        self.assertTrue(all("no one rule" in f for f in found), found[:3])

    def test_a_broken_number_mended_is_found(self):
        def mended(lang, r, text):
            if r.kind != "breaks":
                return text
            rule, _ = sequence.found(r)
            return text.replace(sequence.listed(lang, r), sequence.listed(
                lang, replace(r, shown=sequence.terms(rule, len(r.shown)))), 1)
        found = self.mutated("es", mended)
        self.assertEqual(len(found), sequence.RECORDS["breaks"])
        self.assertTrue(all("no one rule" in f for f in found), found[:3])

    def test_a_question_of_another_kind_is_found(self):
        def other(lang, r, text):
            if r.kind != "letters":
                return text
            return text.replace(sequence.ask(lang, r, r.questions[0]),
                                sequence.ask(lang, replace(r, kind="numbers"), r.questions[0]))
        found = self.mutated("uk", other)
        self.assertEqual(len(found), sequence.RECORDS["letters"])
        self.assertTrue(all("is no question" in f for f in found), found[:3])

    def test_the_audit_wants_every_form(self):
        lang = load("en")
        self.assertEqual(audit.sequencing(lang), [])
        rules = {k: v for k, v in lang.sequence["rules"].items() if k != "alternate"}
        self.assertEqual(audit.sequencing(replace(lang, sequence=dict(lang.sequence, rules=rules))),
                         ["sequence rules: no alternate"])


if __name__ == "__main__":
    unittest.main()
