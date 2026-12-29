"""python -m unittest nsm.test_transfer

Transfer records (core/transfer.py): the same words in two situations, an
analogy, what carries over from one thing to another, what a few cases say
of all. Each kind has its share of records in every language, its answers
fall evenly so that none is a safe guess, the answers agree with the world
worked out another way, and the validator reads every record back and finds
a wrong answer or a false world.
"""

from __future__ import annotations

import unittest
from collections import Counter
from dataclasses import replace
from unittest import mock

from nsm import validate
from nsm.core import calendar, geography, science, transfer
from nsm.core.realize import Language

LANGS = ("de", "en", "es", "fr", "pl", "uk")


def share(counts: Counter, key) -> float:
    return counts[key] / sum(counts.values())


class Records(unittest.TestCase):
    def test_every_kind_in_every_language(self):
        for code in LANGS:
            made = transfer.records(Language.load(code))
            kinds = Counter(transfer.kind(r) for r, _ in made)
            self.assertEqual(set(kinds), set(transfer.KIND_NAMES), code)
            self.assertTrue(all(120 <= n <= 240 for n in kinds.values()), (code, kinds))
            texts = [text for _, text in made]
            self.assertEqual(len(texts), len(set(texts)), code)
            self.assertEqual(len(made), len(transfer.made()), code)

    def test_none_without_language_data(self):
        lang = Language.load("en")
        self.assertEqual(transfer.records(replace(lang, transfer={})), [])

    def test_language_data_complete(self):
        for code in LANGS:
            self.assertEqual(transfer.problems(Language.load(code)), [], code)

    def test_transfer_answers_fall_evenly(self):
        answers = Counter(transfer.told(r, k, w) for r in transfer.made() if isinstance(r, transfer.Transfer)
                          for k, w in r.asked)
        for answer in (True, False, None):
            self.assertTrue(0.28 < share(answers, answer) < 0.39, answers)

    def test_only_what_decides_carries_over(self):
        for r in transfer.made():
            if not isinstance(r, transfer.Transfer) or r.family != "material":
                continue
            self.assertEqual(science.BEHAVES[science.MADE_OF[r.a]], r.does)
            self.assertIn(r.material, transfer.MAY_BE.get(r.same, [science.MADE_OF.get(r.same)]))
            # the one that shares a colour or a size only: the world leaves its material open
            self.assertIn(r.like, transfer.MAY_BE)
            self.assertIsNone(transfer.told(r, r.like, r.does))

    def test_samples_and_rules_fall_evenly(self):
        made = transfer.made()
        alls = Counter(transfer.sample_all(r) for r in made if isinstance(r, transfer.Sample))
        rules = Counter("other" if r.elsewhere else "most" if r.most else "all"
                        for r in made if isinstance(r, transfer.Rule))
        for counts in (alls, rules):
            self.assertTrue(all(0.3 < share(counts, k) < 0.37 for k in counts) and len(counts) == 3, counts)

    def test_samples_are_what_a_basket_can_hold(self):
        for r in transfer.made():
            if isinstance(r, transfer.Sample):
                self.assertTrue(3 <= r.seen <= r.total)
                self.assertIn(r.color, transfer.COLORS[r.thing])
                self.assertTrue(not r.other or r.other in transfer.COLORS[r.thing])

    def test_analogy_options_hold_one_right_term(self):
        made = [r for r in transfer.made() if isinstance(r, transfer.Analogy)]
        self.assertEqual(set(Counter(r.rel for r in made)), set(transfer.RELATIONS))
        where = Counter()
        for r in made:
            if r.options:
                right = [o for o in r.options if transfer.fits(r.rel, r.c, o)]
                self.assertEqual(right, [transfer.term(r.rel, r.c)])
                where[r.options.index(right[0])] += 1
        self.assertTrue(all(0.25 < share(where, i) < 0.42 for i in range(3)), where)

    def test_a_note_names_the_day_by_when_it_was_written(self):
        lang = Language.load("en")
        days = Counter()
        for r, text in transfer.records(lang):
            if isinstance(r, transfer.Day):
                lines = text.split("\n")
                day = lang.calendar["days"]["nom"][(r.a + transfer.WORDS[r.word]) % 7]
                self.assertEqual(lines[2], f"< On {day}.")
                self.assertNotEqual(lines[2], lines[4].replace("Then on", "On"))
                days[day] += 1
        self.assertEqual(len(days), 7)

    def test_seasons_are_opposite_in_the_south(self):
        uk = Language.load("uk")
        seasons = Counter()
        for r, text in transfer.records(uk):
            if isinstance(r, transfer.Season):
                self.assertGreater(geography.COORDS[r.north][0], 23)
                self.assertLess(geography.COORDS[r.south][0], -23)
                north = calendar.season(r.month)
                self.assertEqual(transfer.season_in(r.south, r.month), (north + 2) % 4)
                lines = text.split("\n")
                self.assertNotEqual(lines[2], lines[4])
                seasons[lines[2]] += 1
        self.assertEqual(len(seasons), 4)


class Check(unittest.TestCase):
    def test_reads_every_record_back(self):
        for code in LANGS:
            with self.subTest(code=code):
                self.assertEqual(validate.transferred(Language.load(code)), [])

    def test_finds_a_wrong_answer(self):
        for code in ("uk", "en"):
            lang = Language.load(code)
            made = transfer.records(lang)[::23]
            wrong = []
            for (r, text), (_, other) in zip(made, made[1:] + made[:1]):
                lines, theirs = text.split("\n"), other.split("\n")
                lines[2] = next((t for t in theirs[2::2] if t != lines[2]), "< ?")
                wrong.append((r, "\n".join(lines)))
            with mock.patch.object(transfer, "records", lambda lang: wrong):
                found = validate.transferred(lang)
            self.assertEqual(len({f.split(": ")[0] for f in found}), len(made), code)

    def test_finds_a_false_world(self):
        en = Language.load("en")
        first = next(r for r in transfer.made() if isinstance(r, transfer.Transfer) and r.family == "material")
        key = next(k for k, m in science.MADE_OF.items() if m != first.material)
        north = next(r for r in transfer.made() if isinstance(r, transfer.Season))
        false = [replace(first, a=key),                         # a thing of another material
                 replace(north, north=north.south, south=north.north)]   # the halves swapped
        made = [(r, transfer.render(en, r)) for r in false]
        with mock.patch.object(transfer, "records", lambda lang: made):
            found = validate.transferred(en)
        self.assertEqual(len(found), len(false), found)


if __name__ == "__main__":
    unittest.main()
