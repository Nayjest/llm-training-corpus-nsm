"""Symbolic records: every kind renders in every language, and its
answer is the one its question's own data gives (nsm.validate's
`symbolics` check over the same records); the kinds are the pilot's
skills, and twenty-five of them in words; every output is decidable from its
prompt; every written step holds; a trainer's draws keep to their split.

    python -m unittest nsm.test_symbolic
"""

from __future__ import annotations

import dataclasses
import random
import re
import unittest
from unittest import mock

from nsm import audit, chat, validate
from nsm.__main__ import one_pass
from nsm.core import symbolic
from nsm.core.realize import Language

LANGS = tuple(Language.available())
# a written step: x op y=z, a long-division line with its remainder, a
# doubling with the next bit, a numbered term
STEP = re.compile(r"^(?:t\d+=)?(\d+)(\+|-|\*|//)(\d+)=(-?\d+)(?: r(\d+))?$")
HORNER = re.compile(r"^(\d+)\*2\+([01])=(\d+)$")


def _wrong_steps(answer: str) -> list[str]:
    bad = []
    for line in answer.rstrip(".").split(" ; "):
        h = HORNER.match(line)
        if h:
            if int(h[3]) != int(h[1]) * 2 + int(h[2]):
                bad.append(line)
            continue
        m = STEP.match(line)
        if not m:
            continue
        x, op, y, z, r = int(m[1]), m[2], int(m[3]), int(m[4]), m[5]
        if op == "//":
            ok = z == x // y and (r is None or int(r) == x % y)
        else:
            ok = z == {"+": x + y, "-": x - y, "*": x * y}[op]
        if not ok:
            bad.append(line)
    return bad


class Records(unittest.TestCase):
    def test_every_kind_renders_and_reads_back(self):
        for code in LANGS:
            lang = Language.load(code)
            self.assertEqual(audit.symbolics(lang), [], code)
            self.assertEqual(validate.symbolics(lang), [], code)
            records = symbolic.records(lang)
            self.assertEqual(one_pass("symbolic", lang, 10), records[:10])
            kinds = {r.kind for r, _t in records}
            self.assertEqual(kinds, set(symbolic.KINDS), code)

    def test_the_same_problem_in_every_language(self):
        made = symbolic.made()
        for code in ("uk", "es", "pl"):
            lang = Language.load(code)
            for r, mine in zip(made, symbolic.records(lang)):
                self.assertEqual(r, mine[0])

    def test_a_record_is_a_line_a_turn_and_reads_as_messages(self):
        for code in LANGS:
            lang = Language.load(code)
            for r, text in symbolic.records(lang):
                lines = text.split("\n")
                self.assertTrue(all(line.startswith(("> ", "< ")) for line in lines), text)
                turns = symbolic.turns_of(lang, r)
                messages = [m for q, a in turns for m in ({"role": "user", "content": q},
                                                          {"role": "assistant", "content": a})]
                self.assertEqual(chat.messages_of(text), messages)

    def test_every_written_step_holds(self):
        lang = Language.load("en")
        rng = random.Random(3)
        for kind, spec in symbolic.KINDS.items():
            if not spec.steps:
                continue
            for _ in range(200):
                answer = symbolic.draw(kind, rng, lang).turns[-1][1]
                self.assertEqual(_wrong_steps(answer), [], f"{kind}: {answer}")

    def test_the_release_has_no_test_problem(self):
        self.assertFalse(any(symbolic.is_test(r) for r in symbolic.made()))


class Catalogue(unittest.TestCase):
    """The kinds are the pilot's skills (`experiments/catalogue/cases.py`)
    with their levels and prerequisites, but for the ones no corpus
    record can hold."""

    def test_the_pilots_skills_with_their_levels(self):
        from experiments.catalogue.cases import CASES
        pilot = {kind: spec for kind, spec in symbolic.KINDS.items() if not spec.sibling}
        self.assertEqual(set(pilot) | set(symbolic.EXCLUDED), set(CASES))
        self.assertFalse(set(pilot) & set(symbolic.EXCLUDED))
        for kind, spec in pilot.items():
            level, _intent, needs = CASES[kind]
            self.assertEqual(spec.level, level, kind)
            self.assertEqual(set(spec.needs), set(needs), kind)

    def test_categories_in_order_and_levels_sorted(self):
        cats = [spec.category for spec in symbolic.KINDS.values()]
        self.assertEqual(cats, sorted(cats, key=symbolic.CATEGORIES.index))
        for cat in symbolic.CATEGORIES:
            levels = [s.level for s in symbolic.KINDS.values() if s.category == cat]
            self.assertEqual(levels, sorted(levels), cat)


class Decidable(unittest.TestCase):
    """Rule 13 of experiments/README.md: two prompts that do not differ in
    what they ask never expect different shapes of answer. A wording
    (frame and clause, every slot one blank) belongs to kinds that all
    show their steps or all do not."""

    def test_a_wording_asks_for_steps_or_for_none(self):
        for code in LANGS:
            shapes: dict[str, set[bool]] = {}
            for wording, spec, _out in _wordings(code):
                shapes.setdefault(wording, set()).add(spec.steps)
            mixed = [w for w, steps in shapes.items() if len(steps) > 1]
            self.assertEqual(mixed, [], code)

    def test_a_wording_asks_for_words_or_for_digits(self):
        """A question answers in the form its numbers are said in, unless
        it asks for the other: no wording, its numbers said one way, is
        answered both in words and in digits."""
        for code in LANGS:
            outputs: dict[tuple[str, bool], set[str]] = {}
            for wording, spec, out in _wordings(code):
                outputs.setdefault((wording, out[0]), set()).add(out[1])
            mixed = [w for w, out in outputs.items() if len(out) > 1]
            self.assertEqual(mixed, [], code)


def _wordings(code: str):
    """Every wording of every kind, its slots blank: (wording, kind,
    (numbers said in words, answered in)). A kind in words is asked in
    words, in words with each sentence asking for digits or for digits
    first (`via`), or in digits."""
    said = Language.load(code).symbolic
    blank = lambda text: re.sub(r"\{\w+(?::\w+)?\}", "{}", text)  # noqa: E731
    for kind, spec in symbolic.KINDS.items():
        if spec.sibling:
            asks = said["words"]["asks"][kind]
            for template in asks["words"]:
                yield blank(template), spec, (True, "words")
                for ask in said["words"]["digits"]:
                    yield blank(f"{template} {ask}"), spec, (True, "digits")
                for ask in said["words"]["via"] if symbolic.words.SPECS[kind].via else ():
                    yield blank(f"{template} {ask}"), spec, (True, "via")
            for template in asks.get("digits", []):
                yield blank(template), spec, (False, "words")
            continue
        for frame in said["asks"][spec.intent]:
            for clause in said["clauses"][kind]:
                yield blank(frame.replace("{data}", clause)), spec, (False, "digits")


class Words(unittest.TestCase):
    """The kinds in words: the problems of their siblings, on the same
    side of every split, read back from the words alone."""

    def test_a_kind_in_words_is_its_siblings_problem(self):
        for kind, spec in symbolic.KINDS.items():
            if not spec.sibling:
                continue
            sibling = symbolic.KINDS[spec.sibling]
            self.assertEqual((spec.level, spec.needs, spec.steps),
                             (sibling.level, (spec.sibling,), sibling.steps), kind)
            self.assertEqual(symbolic.is_fact(kind), symbolic.is_fact(spec.sibling), kind)
            rng = random.Random(kind)
            for _ in range(50):
                r = symbolic.draw(kind, rng, "en").record
                mine = symbolic.Record(spec.sibling, **{f: getattr(r, f) for f in
                                                        ("seq", "expr", "n", "value", "sep")})
                self.assertEqual(symbolic.canonical_key(r), symbolic.canonical_key(mine), kind)
                self.assertEqual(symbolic.is_test(r), symbolic.is_test(mine), kind)

    def test_every_form_is_drawn_and_read_back(self):
        for code in LANGS:
            lang = Language.load(code)
            rng = random.Random(code)
            for kind, spec in symbolic.KINDS.items():
                if not spec.sibling:
                    continue
                forms = set()
                for _ in range(60):
                    sample = symbolic.draw(kind, rng, lang)
                    r = sample.record
                    forms.add(r.form)
                    back = symbolic.read_question(kind, sample.turns[0][0], lang)
                    self.assertEqual(back, dataclasses.replace(r, variant=0), sample.text)
                    self.assertEqual(symbolic.compute(back), symbolic.compute(r), sample.text)
                spec = symbolic.words.SPECS[kind]
                drawn = symbolic.words.forms(spec) if symbolic.words.VIA else spec.forms
                self.assertEqual(forms, set(drawn), kind)

    def test_answers_in_words_and_in_digits(self):
        uk, en = Language.load("uk"), Language.load("en")

        def text(lang, kind, form, **data):
            return symbolic.render(lang, symbolic.Record(kind, form=form, **data))
        self.assertEqual(text(uk, "mul_table_words", "words", expr="7*8"),
                         "> Скільки буде сім помножити на вісім?\n< П'ятдесят шість.")
        self.assertEqual(text(uk, "mul_table_words", "to_digits", expr="7*8"),
                         "> Скільки буде сім помножити на вісім? Відповідь дай цифрами.\n< 56.")
        self.assertEqual(text(uk, "mul_table_words", "from_digits", expr="7*8"),
                         "> Скільки буде 7*8? Відповідай словами.\n< П'ятдесят шість.")
        self.assertEqual(text(uk, "div_mod_words", "words", expr="37%3"),
                         "> Яка остача від ділення тридцяти семи на три?\n< Один.")
        self.assertEqual(text(en, "div_rem_words", "to_digits", expr="37//3"),
                         "> Divide thirty-seven by three, with a remainder. Answer in digits.\n< 12 r1.")
        self.assertEqual(text(en, "add_column_words", "words", expr="37+48"),
                         "> Add thirty-seven and forty-eight by place value: the tens first, then "
                         "the ones, then both together.\n< Thirty plus forty is seventy; seven plus "
                         "eight is fifteen; seventy plus fifteen is eighty-five.")
        self.assertEqual(text(en, "add_column_words", "to_digits", expr="37+48").split("\n")[1],
                         "< " + symbolic.compute(symbolic.Record("add_column", expr="37+48")) + ".")


class Stream(unittest.TestCase):
    """What a trainer draws: fresh records of one kind, on their split."""

    def test_fact_limit_counts_distinct_problems_and_stops_once_exceeded(self):
        kind = "add_100"
        draws = [symbolic.Record(kind, expr=e) for e in ("1+2", "2+1", "3+4", "3+5")]
        with mock.patch.object(symbolic, "FACT_LIMIT", 2):
            with mock.patch.object(symbolic, "_built", side_effect=draws):
                self.assertTrue(symbolic.is_fact.__wrapped__(kind, draws=3))
            with mock.patch.object(symbolic, "_built", side_effect=draws) as built:
                self.assertFalse(symbolic.is_fact.__wrapped__(kind, draws=5))
                self.assertEqual(built.call_count, 4)

    def test_draws_keep_to_their_split(self):
        rng = random.Random(0)
        for kind in symbolic.KINDS:
            for split in ("train", "test"):
                sample = symbolic.draw(kind, rng, "uk", split=split)
                fact = symbolic.is_fact(kind)
                self.assertEqual(sample.split, "train" if fact else split, kind)
                self.assertEqual(symbolic.is_test(sample.record), not fact and split == "test")
                self.assertEqual(sample.key, symbolic.canonical_key(sample.record))
                self.assertEqual(sample.text, symbolic.render(Language.load("uk"), sample.record))

    def test_a_problem_and_its_mirror_share_a_key(self):
        def key(kind: str, **data) -> str:
            return symbolic.canonical_key(symbolic.Record(kind, **data))
        self.assertEqual(key("add_100", expr="23+45"), key("add_100", expr="45+23"))
        self.assertEqual(key("add_100", expr="23+45"), key("add_column", expr="45+23"))
        self.assertEqual(key("gcd_small", expr="gcd(12,8)"), key("gcd_small", expr="gcd(8,12)"))
        self.assertEqual(key("compare_vals", seq=(3, 9)), key("compare_vals", seq=(9, 3)))
        self.assertNotEqual(key("sub_small", expr="9-3"), key("sub_small", expr="3-9"))
        self.assertNotEqual(key("add_100", expr="23+45", variant=1), key("add_100", expr="23+46"))

    def test_a_split_is_a_sixteenth(self):
        rng = random.Random(1)
        records = [symbolic.draw("add_column", rng, "en").record for _ in range(10)]
        self.assertFalse(any(symbolic.is_test(r) for r in records))
        keys = {symbolic.canonical_key(symbolic.Record("add_100", expr=f"{a}+{b}"))
                for a in range(10, 100) for b in range(a, 100)}
        share = sum(symbolic.is_test(symbolic.Record("add_100", expr=k[10:-2])) for k in keys)
        self.assertAlmostEqual(share / len(keys), 1 / symbolic.TEST_SHARE, delta=0.01)


if __name__ == "__main__":
    unittest.main()
