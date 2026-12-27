"""The book vocabulary is taught before it is applied."""

from __future__ import annotations

import unittest
from collections import Counter
from unittest.mock import patch

from nsm import audit, book_coverage, concepts, release, validate
from nsm.core import application, meaning, words
from nsm.core.corpus import Item
from nsm.core.realize import Language


# Gap order in the category-balanced top 200, against the 0.6.0 train split.
FIRST = """example fact problem idea effect machine consider system theory
process value nature lead principle sense""".split()
REST = """science control produce level important simple model general individual
probability difference earth data method exist matter hold describe population
information represent interest condition natural experience view society type
god remain weight provide require gene smoke increase path experiment causal
scientific outcome diagram""".split()
TARGETS = set(FIRST + REST)
SUPPORT = book_coverage.SUPPORT
ADDED = set("""come call world new case change end get set let state follow show term mind
knowledge keep speak action explain study common bring test house low line early open argument""".split())


class Application(unittest.TestCase):
    def test_new_revisits_are_at_a_higher_level(self):
        keys = """knowledge study explain problem idea test change value machine control
                  condition theory learn evidence rule consider method information view simple""".split()
        c = concepts.loaded()
        for code in Language.available():
            deeper = meaning.deeper_entries(code)
            for key in keys:
                self.assertTrue(any(e.id == key and e.level > c.levels[key] and e.lines
                                    for e in deeper), (code, key))

    def test_generic_questions_separate_overlapping_readings(self):
        conflicts = [{"value", "weight", "probability"}, {"causal", "theory"},
                     {"effect", "outcome"}, {"condition", "important"}, {"science", "scientific"}]
        for bank in application.groups("unseen"):
            for conflict in conflicts:
                self.assertLessEqual(len(conflict.intersection(bank)), 1, (bank, conflict))

    def test_strictly_earlier_definitions(self):
        c = concepts.loaded()
        self.assertEqual((len(FIRST), len(REST), len(TARGETS)), (15, 42, 57))
        for code in Language.available():
            entries = {e.id: e for e in meaning.entries(code)}
            for key in TARGETS | ADDED | (SUPPORT - {"sound"}):
                e = entries[key]
                self.assertTrue(e.lines, (code, key))
                self.assertEqual([sorted(meaning.molecules(line)) for line in e.lines],
                                 [sorted(meaning.molecules(line)) for line in c.cards[key].explication])
                for child in c.below(key):
                    self.assertLess(entries[child].level, e.level, (code, key, child))

    def test_pairs_never_repeat_and_positions_balance(self):
        pairs = set()
        counts = Counter()
        c = concepts.loaded()
        for r in application.made():
            if r.match:
                self.assertIn(r.ask, {case.role for case in r.cases})
                self.assertIn(len(r.cases), (2, 3, 4))
                continue
            a, b = r.cases
            self.assertNotEqual(a.role, b.role)
            self.assertIn(r.ask, (a.role, b.role))
            counts[r.ask, a.role == r.ask] += 1
            pair = frozenset((a, b))
            self.assertNotIn(pair, pairs)
            pairs.add(pair)
            ids = concepts.application_ids(r)
            self.assertTrue({a.role, b.role, r.ask} <= ids)
            for k in ids:
                if k.startswith("context:"):
                    self.assertTrue(c.says(k))
                    self.assertTrue(all(c.cards[card].explication for card in c.says(k)))
                else:
                    self.assertTrue(c.cards[k].explication)
            self.assertGreaterEqual(concepts.level_of(ids, c), c.levels[r.ask])
        self.assertTrue(TARGETS <= {k for k, _ in counts})
        for key in TARGETS:
            self.assertEqual(counts[key, True], counts[key, False], key)
            self.assertGreaterEqual(counts[key, True], 2)

    def test_training_split_covers_every_target(self):
        ranked = book_coverage.ranked()
        self.assertEqual(len(ranked), 200)
        self.assertEqual([k for k in ranked if k in TARGETS], FIRST + REST)
        weak = set("case form life cause possible law object action variable history self eye".split())
        for code in Language.available():
            lang = Language.load(code)
            for row in book_coverage.coverage(lang):
                key = row["lemma"]
                self.assertTrue(row["primitive"] or row["definitions"] >= 2, row)
                self.assertEqual(row["fit"], 1, row)
                self.assertGreaterEqual(row["application"], 7 if key in TARGETS else 1, row)
                self.assertEqual(row["valid"], int(key in TARGETS), row)
                self.assertEqual(row["probe"], 0, row)
                self.assertGreaterEqual(min(row["practice_layers"]), row["layer"], row)
                self.assertGreaterEqual(row["situations"], 3 if key in TARGETS else
                                        2 if key in weak else 1, row)

    def test_validator_reads_only_the_text(self):
        for code in Language.available():
            lang = Language.load(code)
            self.assertFalse(audit.applications(lang))
            self.assertFalse(validate.applications(lang))
            rows = application.records(lang)
            text = next(t for r, t in rows if not r.match and not r.copy)
            a, b, ask, answer = text.splitlines()
            other = "< B." if answer == "< A." else "< A."
            swapped = [f"A. {b[3:]}", f"B. {a[3:]}", ask]
            samples = ["\n".join(lines) for lines in (
                (a, b, ask, other), (a, "B. " + a[3:], ask, answer),
                (*swapped, answer), (a, b, "> ?", answer), (*swapped, other))]
            with patch.object(validate, "records_of", return_value=[(None, s) for s in samples]):
                self.assertEqual(validate.applications(lang),
                                 [f"application: «{s}»" for s in samples[:-1]])
            for size in (2, 3, 4):
                sample = next(t for r, t in rows if r.copy and len(r.cases) == size)
                options = sample.splitlines()[:-2]
                stem, answer = sample.rsplit("\n< ", 1)
                other = next(s[3:] for s in options if s[3:] != answer)
                wrong = stem + "\n< " + other
                with patch.object(validate, "records_of", return_value=[(None, wrong)]):
                    self.assertEqual(validate.applications(lang), [f"application: «{wrong}»"])

    def test_headword_choices_are_recoverable_from_the_clue(self):
        for code in Language.available():
            lang = Language.load(code)
            held = release.Held.of(lang)
            rows = [(q, words.render(lang, q)) for q in words.fits(lang)]
            expected = set(book_coverage.ranked()) | SUPPORT
            self.assertEqual(Counter(q.key for q, _ in rows), Counter(expected))
            seen = set()
            for q, text in rows:
                self.assertEqual(len(q.ids), 4)
                self.assertIn(f"book:{q.key}", q.ids)
                if release.split_of(Item(type="words", text=text, tags=q.tags), held) == "train":
                    seen.add(q.key)
            self.assertEqual(seen, expected)
            # A different answer from the same menu must be rejected even
            # if the internal key has also been changed to that answer.
            wrong = rows[0][1].splitlines()[0] + "\n" + rows[1][1].splitlines()[1]
            broken = rows[0][1].split("]")[0] + "] ?\n" + rows[0][1].splitlines()[1]
            tests = rows + [(rows[1][0], wrong), (rows[0][0], broken)]
            with patch.object(validate, "records_of", return_value=tests):
                self.assertEqual(validate.wordings(lang, None),
                                 [f"words: «{s}»" for s in (wrong, broken)])


if __name__ == "__main__":
    unittest.main()
