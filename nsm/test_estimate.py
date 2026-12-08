"""python -m unittest nsm.test_estimate

Estimate records (core/estimate.py): a number rounded, a sum, a price
or a time estimated, how big a number is, the estimate set against the
exact value. The test finds every answer again by arithmetic of its
own: rounding with decimal half-up, the nearest of the choices by
trying each, a time of day by counting minutes from midnight, every
equation an answer says worked out again from the text. The validator
reads the numbers back from the text, so a wrong answer, an equation
that does not hold or does not round the record's numbers, a number
halfway where the rule is not said, or money too close to the cost
fails.
"""

from __future__ import annotations

import functools
import math
import re
import unittest
from collections import Counter
from dataclasses import replace
from decimal import ROUND_HALF_UP, Decimal
from unittest import mock

from nsm import audit, validate
from nsm.core import estimate
from nsm.core.estimate import Question, Record
from nsm.core.realize import Language

LANGS = ("en", "es", "pl", "uk")
load = functools.cache(Language.load)


def half_up(n: int, unit: int) -> int:
    return int((Decimal(n) / unit).quantize(Decimal(1), ROUND_HALF_UP)) * unit


def first_digit(n: int) -> int:
    return half_up(n, 10 ** (len(str(n)) - 1))


SPANS = {"seconds_hour": 60 * 60, "minutes_day": 24 * 60, "seconds_day": 24 * 60 * 60,
         "hours_week": 7 * 24, "minutes_week": 7 * 24 * 60, "seconds_week": 7 * 24 * 3600,
         "hours_year": 365 * 24, "minutes_year": 365 * 24 * 60}


def of(kind: str) -> list[Record]:
    return [r for r in estimate.made() if r.kind == kind]


class Arithmetic(unittest.TestCase):

    def test_rounding_is_half_up(self):
        for unit in (10, 100, 1000):
            for n in range(1, 30 * unit, 7):
                self.assertEqual(estimate.rounded(n, unit), half_up(n, unit), (n, unit))
        for n in range(1, 100000, 37):
            self.assertEqual(estimate.leading(n), first_digit(n), n)

    def test_round(self):
        for r in of("round"):
            for q in r.questions:
                got = estimate.answer(r, q)
                if q.kind in ("to", "nearer"):
                    self.assertEqual(got, half_up(q.n, q.unit), q)
                    low = q.n - q.n % q.unit
                    if q.kind == "nearer":
                        self.assertLess(abs(q.n - got), abs(q.n - (2 * low + q.unit - got)), q)
                else:            # the edge of what rounds to q.n
                    rounds = [m for m in range(q.n - q.unit, q.n + q.unit) if half_up(m, q.unit) == q.n]
                    self.assertEqual(got, min(rounds) if q.kind == "least" else max(rounds), q)

    def test_estimates_and_exact_values(self):
        for r in estimate.made():
            if not r.terms:
                continue
            signs = {"add": sum, "sub": lambda t: t[0] - t[1], "mul": math.prod}[r.op]
            est = signs([half_up(t, r.unit) for t in r.terms])
            exact = signs(list(r.terms))
            self.assertNotEqual(est, exact, r)
            for q in r.questions:
                got = estimate.answer(r, q)
                if q.kind in ("estimate", "about"):
                    self.assertEqual(got, est, r)
                if q.kind == "exact":
                    self.assertEqual(got, exact, r)
                if q.kind == "check":       # the exact value, or one a digit off: ten times
                    self.assertEqual(got, q.n == exact, r)
                    self.assertIn(q.n, (exact, exact * 10, exact // 10), r)
                if q.kind == "enough":      # the estimate and the exact cost agree, with room
                    self.assertEqual(got, est <= q.n)
                    self.assertEqual(got, exact <= q.n)
                    self.assertGreaterEqual(min(abs(q.n - est), abs(q.n - exact)), r.unit, r)
                if q.kind == "change":
                    self.assertEqual(got, q.n - est)
                    self.assertGreater(q.n, exact)
                if q.kind == "arrive":
                    hours, minutes = divmod(q.n + est, 60)
                    self.assertEqual(estimate.clock(got), f"{hours}:{minutes:02d}")
                    self.assertLess(hours, 13, r)

    def test_magnitude(self):
        for r in of("magnitude"):
            for q in r.questions:
                self.assertEqual(len(q.options), estimate.CHOICES)
                self.assertTrue(all(b == 10 * a for a, b in zip(q.options, q.options[1:])), q)
                target = {"nearest": q.n, "product": math.prod(q.terms)}.get(q.kind) or SPANS[q.fact]
                best = min(q.options, key=lambda o: abs(o - target))
                self.assertEqual(estimate.answer(r, q), best, q)
                self.assertTrue(0.7 * best <= target <= 1.5 * best, q)
                if q.kind == "product":
                    self.assertEqual(best, math.prod(first_digit(t) for t in q.terms), q)

    def test_no_number_halfway_but_with_the_rule(self):
        for r in estimate.made():
            self.assertFalse([t for t in r.terms if t % r.unit == r.unit // 2], r)
            for q in r.questions:
                if q.kind == "nearer" or q.kind == "to" and not r.rule:
                    self.assertNotEqual(q.n % q.unit, q.unit // 2, (r, q))
        self.assertTrue([q for r in of("round") for q in r.questions
                         if q.kind == "to" and q.n % q.unit == q.unit // 2])

    def test_by_hand(self):
        shop = Record("shop", terms=(38, 12, 147), person=8,
                      questions=(Question("about"), Question("enough", 250), Question("exact")))
        lines = estimate.render(load("uk"), shop).split("\n")
        self.assertEqual(lines[1:], [
            "> Округли ціни до десятків. Скільки приблизно коштують усі три речі разом?",
            "< Приблизно 200 гривень: 40 + 10 + 150 = 200.",
            "> У Миколи є 250 гривень. Чи вистачить йому грошей?",
            "< Так: разом це приблизно 200 гривень.",
            "> Скільки точно коштують усі три речі? На скільки це відрізняється від оцінки?",
            "< 197 гривень: на 3 гривні менше за оцінку."])
        self.assertEqual(estimate.render(load("uk"), shop),
                         estimate.__doc__.split("\n\n")[2].replace("\n    ", "\n").strip())
        rule = Record("round", True, questions=(Question("to", 4638, 100), Question("nearer", 347, 100),
                                                 Question("most", 350, 10)))
        self.assertEqual(estimate.render(load("uk"), rule),
                         estimate.__doc__.split("\n\n")[1].replace("\n    ", "\n").strip())
        calc = Record("calc", op="mul", terms=(48, 21), person=1,
                      questions=(Question("estimate"), Question("check", 10080), Question("exact")))
        self.assertEqual(estimate.render(load("en"), calc).split("\n"), [
            "> Round each number to the nearest ten and estimate 48 × 21.", "< 50 × 20 = 1,000.",
            "> Mary worked out that 48 × 21 = 10,080. Can that be right?",
            "< No: 50 × 20 = 1,000, and 10,080 is much more than that.",
            "> Work out 48 × 21 exactly. How far is the estimate from the exact value?",
            "< 1,008: 8 more than the estimate."])
        trip = Record("time", terms=(12, 48, 23), person=0, ride="train",
                      questions=(Question("about"), Question("arrive", 10 * 60 + 30), Question("exact")))
        self.assertEqual(estimate.render(load("uk"), trip).split("\n"), [
            "Дорога Івана до бабусі складається з трьох частин: 12 хвилин пішки, 48 хвилин потягом"
            " і 23 хвилини пішки.",
            "> Округли кожну частину до десятків хвилин. Скільки приблизно триває вся дорога?",
            "< Приблизно 80 хвилин: 10 + 50 + 20 = 80.",
            "> Іван вирушає о 10:30. Приблизно о котрій він буде в бабусі?",
            "< Приблизно об 11:50.",
            "> Скільки точно триває дорога? На скільки це відрізняється від оцінки?",
            "< 83 хвилини: на 3 хвилини більше за оцінку."])
        span = Record("magnitude", questions=(Question("units", fact="seconds_day",
                                                       options=(90, 900, 9000, 90000)),))
        self.assertEqual(estimate.render(load("pl"), span).split("\n"), [
            "> Ile mniej więcej sekund ma doba: 90, 900, 9000 czy 90 000?",
            "< 90 000: 24 · 60 · 60 = 86 400."])
        self.assertEqual([estimate.counted(load(c), "money", n, "acc") for c, n in (
            ("uk", 21), ("uk", 22), ("uk", 11), ("pl", 21), ("pl", 22), ("es", 1), ("en", 2))],
            ["21 гривню", "22 гривні", "11 гривень", "21 złotych", "22 złote", "1 euro", "2 dollars"])


class Records(unittest.TestCase):

    def test_kinds_and_balance(self):
        made = estimate.made()
        self.assertEqual(Counter(r.kind for r in made), {k: estimate.RECORDS for k in estimate.KINDS})
        for kind in ("check", "enough"):
            said = Counter(estimate.answer(r, q) for r in made for q in r.questions if q.kind == kind)
            self.assertEqual(said[True], said[False], kind)
        units = Counter(q.unit for r in of("round") for q in r.questions)
        self.assertLessEqual(max(units.values()) - min(units.values()), 3, units)
        places = Counter(q.options.index(estimate.answer(r, q)) for r in of("magnitude")
                         for q in r.questions)
        self.assertEqual(set(places), set(range(estimate.CHOICES)))
        self.assertLessEqual(max(places.values()) - min(places.values()), 3, places)
        self.assertEqual(Counter(r.op for r in of("calc")), {"add": 24, "sub": 24, "mul": 12})
        self.assertEqual(Counter(r.ride for r in of("time")), {"bus": 30, "train": 30})

    def test_every_language_says_each_record_once(self):
        for code in LANGS:
            texts = [text for _, text in estimate.records(load(code))]
            self.assertEqual(len(set(texts)), len(texts), code)
            self.assertFalse([t for t in texts if re.search(r"[{}]|  ", t)], code)

    def test_every_equation_holds(self):
        """Each «a + b = c» an answer says, worked out from the text (a
        question may say a result someone got wrong)."""
        for code in LANGS:
            lang = load(code)
            for _, text in estimate.records(lang):
                for line in [line for line in text.split("\n") if line.startswith("< ")]:
                    for left, sign, right in validate._equations(lang, line):
                        worked = {"+": sum, "−": lambda t: t[0] - sum(t[1:])}.get(sign, math.prod)(left)
                        self.assertEqual(worked, right, line)


class Validator(unittest.TestCase):

    def mutated(self, code: str, change) -> list[str]:
        lang = load(code)
        records = [(r, change(lang, r, text)) for r, text in estimate.records(lang)]
        with mock.patch.object(estimate, "records", lambda _: records):
            return validate.estimates(lang)

    def test_the_records_are_clean(self):
        for code in LANGS:
            self.assertEqual(self.mutated(code, lambda lang, r, text: text), [], code)

    def test_a_wrong_answer_is_found(self):
        def wrong(lang, r, text):
            q = r.questions[-1]
            value = estimate.answer(r, q)
            asked = f"> {estimate.ask(lang, r, q)}\n< "
            return text.replace(asked + estimate.said(lang, r, q, value),
                                asked + estimate.said(lang, r, q, value + q.unit // 2 + 1000))
        for code in LANGS:
            found = self.mutated(code, wrong)
            self.assertEqual(len([f for f in found if "the arithmetic gives" in f]), len(estimate.made()))

    def test_an_equation_that_does_not_hold_is_found(self):
        def off(lang, r, text):
            return re.sub(r"(= \d+)\.$", r"\g<1>1.", text, count=1, flags=re.M)
        for code in LANGS:
            found = self.mutated(code, off)
            self.assertTrue([f for f in found if "does not hold" in f], code)

    def test_a_number_not_rounded_is_found(self):
        def unrounded(lang, r, text):
            if r.kind != "shop":
                return text
            q = r.questions[0]
            wrong = replace(r, terms=(r.terms[0] + r.unit,) + r.terms[1:])
            return text.replace(estimate.said(lang, r, q, estimate.answer(r, q)),
                                estimate.said(lang, wrong, q, estimate.answer(wrong, q)))
        found = self.mutated("pl", unrounded)
        self.assertEqual(len([f for f in found if "does not round" in f]), estimate.RECORDS)

    def test_halfway_and_too_close_are_found(self):
        def halfway(lang, r, text):
            if r.kind != "time":
                return text
            wrong = replace(r, terms=(15,) + r.terms[1:])
            return text.replace(estimate.opening(lang, r)[0], estimate.opening(lang, wrong)[0])
        found = self.mutated("es", halfway)
        self.assertEqual(len([f for f in found if "halfway" in f]), estimate.RECORDS)

        def close(lang, r, text):
            q = r.questions[1]
            if q.kind != "enough":
                return text
            near = replace(q, n=estimate.exact(r) + 1)
            return text.replace(estimate.ask(lang, r, q), estimate.ask(lang, r, near))
        found = self.mutated("uk", close)
        self.assertEqual(len([f for f in found if "too close" in f]), estimate.RECORDS // 2)

    def test_the_audit_wants_every_form(self):
        lang = load("pl")
        self.assertEqual(audit.estimating(lang), [])
        money = {"nom": {"one": "złoty", "few": "złote"}, "acc": lang.estimate["money"]["acc"]}
        broken = replace(lang, estimate=dict(lang.estimate, money=money, check="{a[nom]} policzył.",
                                             facts={}))
        found = audit.estimating(broken)
        self.assertIn("estimate money nom: no many", found)
        self.assertIn("estimate check: no expr", found)
        self.assertIn("estimate facts: no seconds_day", found)


if __name__ == "__main__":
    unittest.main()
