"""Paired questions, independent readings and split ownership for two-person tasks."""
from collections import Counter, defaultdict
from itertools import product
import unittest

from nsm.concepts import loaded
from nsm.contrast import measure, selected
from nsm.core.contrast import SPLITS, binding
from nsm.core.contrast.read import solve, validate
from nsm.core.contrast.surface import CODES, people
from nsm.core.contrast.world import Family


class Binding(unittest.TestCase):
    def test_owner_is_shared_across_tasks_languages_and_seeds(self):
        seen = {}
        for part in SPLITS:
            self.assertGreaterEqual(len(binding.pairs(part)), 16)
            for a, b in binding.pairs(part):
                self.assertNotIn((a, b), seen)
                seen[a, b] = part
                for task in binding.TASKS:
                    self.assertEqual(binding.split(task, a, b), part)
        n = len(binding.cast())
        self.assertEqual(len(seen), n*(n-1)//2)
        for task, part in product(binding.TASKS, SPLITS):
            for seed in (2, 55):
                keys = set()
                for code in CODES:
                    batch = next(binding.batches(code, task, seed, part))
                    keys.add(batch.family.key)
                    record = batch.cases[0].record()
                    self.assertEqual(Family.from_record(record).split, part)
                    record["split"] = "valid" if part == "train" else "train"
                    with self.assertRaises(ValueError):
                        Family.from_record(record)
                self.assertEqual(len(keys), 1)
        for key in (("bind-shoes", a, b), ("bind-lines", a, a), ("bind-lines", b, a)):
            with self.assertRaises(ValueError):
                Family(key, {}, ()).split

    def test_no_question_alone_predicts_the_answer(self):
        for code, task in product(CODES, binding.TASKS):
            batches = list(binding.batches(code, task, 7))
            audit = measure(batches)
            counts = {"bind-position": 64, "bind-gift": 144, "bind-race": 144,
                      "bind-scale": 160, "bind-lines": 256, "bind-alias": 256}
            self.assertEqual(audit["first_prompts"], counts[task])
            self.assertEqual(audit["families"], binding.quota(task))
            self.assertEqual(audit["reduced_keys"], 1)
            for batch in batches:
                self.assertEqual({row["changed"] for row in selected(batch)}, {True, False})
                by_question = defaultdict(Counter)
                for case in batch.cases:
                    self.assertTrue(all(loaded().says(k) is not None for k in case.story_ids))
                    (question, answer), = case.turns
                    by_question[question][answer] += 1
                for answers in by_question.values():
                    self.assertEqual(len(answers), 2)
                    self.assertEqual(len(set(answers.values())), 1)
                for pair in batch.pairs():
                    if pair.axis in ("aside", "mention", "rename", "wording", "code-order"):
                        self.assertFalse(pair.changed)
                    elif pair.axis in ("relation", "giver", "arrival", "larger", "alias", "chair", "role"):
                        self.assertTrue(pair.changed)
                messages = batch.cases[0].messages
                messages[1]["content"] = "?"
                with self.assertRaises(ValueError):
                    validate(code, messages)

    def test_first_mentions_alone_cannot_predict_the_code(self):
        for code in CODES:
            for batch in binding.batches(code, "bind-alias", 7):
                names = [people(code)[i]["name"] for i in batch.family.key[1:]]
                results = defaultdict(Counter)
                for case in batch.cases:
                    # Check the displayed order, independent of slot conventions.
                    first = tuple(min(names, key=line.index) for line in case.story.splitlines())
                    results[first, case.queries[0].kind][case.turns[0][1]] += 1
                self.assertEqual(len(results), 8)
                codes = {"uk": ("А.", "Б.")}.get(code, ("A.", "B."))
                self.assertTrue(all(c == dict.fromkeys(codes, 2) for c in results.values()))

    def test_lines_have_independent_orders_and_two_ways_to_select(self):
        for code in CODES:
            for batch in binding.batches(code, "bind-lines", 55):
                digits = binding.render(code, batch.family, 55)
                ordinal = binding.render(code, batch.family, 55, ordinal=True)
                for left, right in zip(digits.cases, ordinal.cases, strict=True):
                    self.assertEqual(left.story, right.story)
                    self.assertEqual(left.turns[0][1], right.turns[0][1])
                    self.assertEqual(left.turns[0][0] != right.turns[0][0], left.queries[0].kind == "row_rank")
                self.assertEqual(len(batch.cases), 64)
                self.assertEqual(len({case.story for case in batch.cases}), 8)
                controls = list(batch.controls())
                self.assertEqual(len(controls), 16)
                for pair in controls:
                    self.assertEqual(pair.axis, "row-wording")
                    self.assertEqual(pair.left.story, pair.right.story)
                    self.assertNotEqual(pair.left.turns, pair.right.turns)
                    self.assertFalse(pair.changed)
                    a, b = batch.family.members[pair.left.member].facts
                    self.assertNotEqual(a.args, b.args)
                for pair in batch.pairs():
                    query = pair.left.queries[0]
                    if pair.axis == "line-order" and query.kind == "shift":
                        self.assertFalse(pair.changed)
                    if pair.axis in ("morning", "evening") and query.kind == "shift":
                        self.assertEqual(pair.changed, pair.axis == ("morning", "evening")[query.args[1]])
                axes = measure([batch])["axes"]
                for key in ("line", "shift"):
                    self.assertEqual((axes[key+"/change"], axes[key+"/same"]), (8, 8))
                self.assertEqual(axes["line-order/change"], 8)

    def test_visible_edits_and_malformed_inputs(self):
        question = "Which letter stands for the person taking notes?"
        report = "In the report, Mary is A and Peter is B."
        note = "Mary chairs the meeting and Peter takes notes."
        self.assertEqual(solve("en", report+"\n"+note, question), "B.")
        self.assertEqual(solve("en", report+"\nMary writes the minutes and Peter leads the meeting.", question), "A.")
        for story in (report, note, report+"\n"+note+"\n"+note, report+"\n"+note.replace("Peter", "Anna"),
                      report+"\n"+note.replace("Peter", "Mary")):
            with self.assertRaises(ValueError):
                solve("en", story, question)
        am, pm = "Morning shift: Peter, Mary.", "Evening shift: Mary, Peter."
        for invalid in (am, pm, am+"\n"+am, pm+"\n"+am.replace("Peter", "Anna")):
            with self.assertRaises(ValueError):
                solve("en", invalid, "Where is Mary on the morning list? Answer 1 or 2.")
        for style in ("On line 1", "On the first line"):
            q = style+", is Peter first or second? Answer 1 or 2."
            self.assertEqual(solve("en", am+"\n"+pm, q), "1.")
            self.assertEqual(solve("en", pm+"\n"+am, q), "2.")
        for q in (question, "Who gives the book?", "Where is Anna on the morning list? Answer 1 or 2."):
            with self.assertRaises(ValueError):
                solve("en", am+"\n"+pm, q)

    def test_hand_checked_polarities(self):
        self.assertEqual(solve("uk", "Тарас отримує книжку від Олі.", "Хто дає книжку?"), "Оля.")
        self.assertEqual(solve("pl", "Maria daje Piotrowi książkę.", "Kto dostaje książkę?"), "Piotr.")
        self.assertEqual(solve("fr", "Le livre est donné à Marie par Jean.", "Qui donne le livre ?"), "Jean.")
        self.assertEqual(solve("es", "Ana cruza la meta después que Pedro.", "¿Quién llega antes a la meta?"), "Pedro.")
        self.assertEqual(solve("de", "Sabine läuft vor Michael ins Ziel.", "Wer kommt später ins Ziel?"), "Michael.")
        q = "I know how many cards Mary has. How do I find the other person's count? Answer ×2 or ÷2."
        self.assertEqual(solve("en", "Mary has twice as many cards as Peter.", q), "÷2.")
        self.assertEqual(solve("en", "Mary has half as many cards as Peter.", q), "×2.")
        self.assertEqual(solve("en", "Peter has twice as many cards as Mary.", q), "×2.")
        with self.assertRaises(ValueError):
            solve("en", "Peter has twice as many cards as Anna.", q)

    def test_cyrillic_aliases_and_french_elision(self):
        story = "У звіті Марічка — це Б, а Євген — А.\nМарічка веде протокол, а Євген головує на засіданні."
        q = "Якою літерою позначено людину, яка веде протокол?"
        self.assertEqual(solve("uk", story, q), "Б.")
        self.assertEqual(solve("uk", story, "Якою літерою позначено людину, яка головує на засіданні?"), "А.")
        with self.assertRaises(ValueError):
            solve("uk", story.replace("Б,", "B,"), q)
        q = ("Je sais combien de cartes possède Jean. Comment calculer le nombre de cartes "
             "de l’autre personne ? Réponds par ×2 ou ÷2.")
        self.assertEqual(solve("fr", "Jean a deux fois plus de cartes qu'Éric.", q), "÷2.")
        self.assertEqual(solve("fr", "Jean a deux fois moins de cartes que Sophie.", q), "×2.")
        for ending in ("que Éric.", "qu'Sophie."):
            with self.assertRaises(ValueError):
                solve("fr", "Jean a deux fois plus de cartes "+ending, q)
