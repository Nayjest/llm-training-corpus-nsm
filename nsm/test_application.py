"""The book vocabulary is taught before it is applied."""

from __future__ import annotations

import unittest
from collections import Counter
from unittest.mock import patch

from nsm import audit, concepts, release, validate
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
SUPPORT = {"ear", "cell", "zero"}


class Application(unittest.TestCase):
    def test_strictly_earlier_definitions(self):
        c = concepts.loaded()
        self.assertEqual((len(FIRST), len(REST), len(TARGETS)), (15, 42, 57))
        for code in Language.available():
            entries = {e.id: e for e in meaning.entries(code)}
            for key in TARGETS | SUPPORT:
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
            a, b = r.cases
            self.assertNotEqual(a.role, b.role)
            self.assertIn(r.ask, (a.role, b.role))
            counts[r.ask, a.role == r.ask] += 1
            pair = frozenset((a, b))
            self.assertNotIn(pair, pairs)
            pairs.add(pair)
            ids = concepts.application_ids(r)
            self.assertTrue({a.role, b.role, r.ask} <= ids)
            self.assertTrue(all(c.cards[k].explication for k in ids))
            self.assertGreaterEqual(concepts.level_of(ids, c), c.levels[r.ask])
        self.assertTrue(TARGETS <= {k for k, _ in counts})
        for key in TARGETS:
            self.assertEqual(counts[key, True], counts[key, False], key)
            self.assertGreaterEqual(counts[key, True], 2)

    def test_training_split_covers_every_target(self):
        # A common noun may double as a held-out surname in one language.
        for code in Language.available():
            lang = Language.load(code)
            held = release.Held.of(lang)
            asked = Counter()
            for r, text in application.records(lang):
                item = Item(type="application", text=text)
                if release.split_of(item, held) == "train":
                    asked[r.ask] += 1
            for key in TARGETS:
                self.assertGreaterEqual(asked[key], 2, (code, key))
            for entry, word, text in meaning.records(lang):
                if entry.id in TARGETS | SUPPORT:
                    item = Item(type="meaning", word=word, text=text)
                    self.assertEqual(release.split_of(item, held), "train", (code, word))

    def test_validator_reads_only_the_text(self):
        for code in Language.available():
            lang = Language.load(code)
            self.assertFalse(audit.applications(lang))
            self.assertFalse(validate.applications(lang))
            _, text = application.records(lang)[0]
            a, b, ask, answer = text.splitlines()
            other = "< B." if answer == "< A." else "< A."
            swapped = [f"A. {b[3:]}", f"B. {a[3:]}", ask]
            samples = ["\n".join(lines) for lines in (
                (a, b, ask, other), (a, "B. " + a[3:], ask, answer),
                (*swapped, answer), (a, b, "> ?", answer), (*swapped, other))]
            with patch.object(validate, "records_of", return_value=[(None, s) for s in samples]):
                self.assertEqual(validate.applications(lang),
                                 [f"application: «{s}»" for s in samples[:-1]])

    def test_headword_choices_are_recoverable_from_the_clue(self):
        for code in Language.available():
            lang = Language.load(code)
            held = release.Held.of(lang)
            rows = [(q, words.render(lang, q)) for q in words.fits(lang)]
            self.assertEqual(Counter(q.key for q, _ in rows), Counter(TARGETS | SUPPORT))
            seen = set()
            for q, text in rows:
                self.assertEqual(len(q.ids), 4)
                self.assertIn(q.key, q.ids)
                if release.split_of(Item(type="words", text=text), held) == "train":
                    seen.update(q.ids)
            self.assertEqual(seen, TARGETS | SUPPORT)
            # A different answer from the same menu must be rejected even
            # if the internal key has also been changed to that answer.
            wrong = rows[0][1].splitlines()[0] + "\n" + rows[1][1].splitlines()[1]
            with patch.object(validate, "records_of", return_value=rows + [(rows[1][0], wrong)]):
                self.assertEqual(validate.wordings(lang, None), [f"words: «{wrong}»"])


if __name__ == "__main__":
    unittest.main()
