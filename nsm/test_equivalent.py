"""Verify binary equivalences from printed facts, independently of latent trace labels."""
from collections import Counter
import hashlib
import io
from itertools import islice
import re
import unittest

from nsm.contrast import extra_pairs, measure, selected
from nsm.core.contrast import equivalent, render, stream
from nsm.core.contrast.read import solve, validate
from nsm.core.contrast.surface import CODES, words
from nsm.core.contrast.world import time


class Equivalence(unittest.TestCase):
    def test_rule_truth_table(self):
        prefix = ("Two players make one move each. There are no draws. "
                  "This round the moves are at 09:00 and 10:00. ")
        event = "\nAfter Helen makes a move, Matthew makes a move."
        for rule, winner in (
                ("The first move always wins.", "Helen."), ("The first move never wins.", "Matthew."),
                ("The last move always loses.", "Helen."), ("The last move never loses.", "Matthew."),
                ("The last move always wins.", "Matthew."), ("The last move never wins.", "Helen."),
                ("The first move always loses.", "Matthew."), ("The first move never loses.", "Helen."),
                ("The first move does not win.", "Matthew."), ("The last move does not win.", "Helen.")):
            self.assertEqual(solve("en", prefix + rule + event, "Who wins this round?"), winner)
        rule = "The first move never loses."
        for story in (prefix.replace("09:00", "10:00") + rule + event,
                      prefix + rule + "\nThis round, Helen plays at 09:00 and Matthew at 10:01.",
                      prefix + rule.replace("never", "rarely") + event):
            with self.assertRaises(ValueError):
                solve("en", story, "Who wins this round?")

    def test_complements_require_two_distinct_outcomes(self):
        row = ("The squares are numbered from left to right. John starts on 20 and Mary on 22. "
               "Mary moves 5 squares to the right. John moves 8 squares to the right.")
        room = "John came into the room at 08:03 for 10 minutes, and Mary at 08:01 for 13 minutes."
        bulbs = ("Pressing button 1 turns on lamp 32 after 10 minutes, and button 2 turns on lamp 54 "
                 "after 20 minutes. John pressed button 1 at 09:09 and Mary pressed button 2 at 09:00.")
        for story, question, answer, tie in (
                (row, "Which of the two is not on the left now?", "John.", row.replace("8 squares", "7 squares")),
                (room, "Which of the two did not leave the room first?", "Mary.", room.replace("13 ", "12 ")),
                (bulbs, "Which of the two lamps did not light up last?", "32.", bulbs.replace("09:09", "09:10"))):
            self.assertEqual(solve("en", story, question), answer)
            with self.assertRaises(ValueError):
                solve("en", tie, question)

    def test_rule_and_event_cross_product(self):
        for code in CODES:
            exposure = Counter()
            language = words(code)
            for batch in islice(stream(code, "dependency", 31), 32):
                if not batch.surface.reading:
                    continue
                exposure[batch.surface.form, batch.surface.reading] += 1
                affirmative = language["always_" + batch.surface.reading][0]
                negative = language["never_" + batch.surface.reading][0]
                original = render(code, batch.family, 31, form=batch.surface.form)
                self.assertEqual([c.turns for c in batch.cases], [c.turns for c in original.cases])
                # The two clock values are the entire family key. Losing either can
                # collapse distinct families into the same prompt across splits.
                for c in batch.cases:
                    self.assertEqual(re.findall(r"\d\d:\d\d", c.story.splitlines()[0]),
                                     [time(t) for t in batch.family.key[1:]])
                for pair in batch.pairs():
                    if pair.axis == "source":
                        positive, inverse = pair.left, pair.right
                        if negative in positive.story:
                            positive, inverse = inverse, positive
                        self.assertIn(affirmative, positive.story)
                        self.assertEqual(positive.story.replace(affirmative, negative), inverse.story)
                        self.assertEqual(pair.changed, pair.left.queries[0].kind != "starter")
            self.assertEqual(len(exposure), 16)
            self.assertEqual(set(exposure.values()), {1})

    def test_comparisons_and_reservations(self):
        for code in CODES:
            for domain in (*equivalent.COMPARISONS, "dependency"):
                samples = 5 if domain == "dependency" else 2
                for split in ("train", "valid", "probe"):
                    batch = list(islice(stream(code, domain, 5, split), samples))[-1]
                    self.assertEqual(batch.surface.reading is not None, split == "train")
                    plain = render(code, batch.family, 5, form=batch.surface.form)
                    changed = set()
                    for a, b in zip(batch.cases, plain.cases, strict=True):
                        self.assertEqual([t[1] for t in a.turns], [t[1] for t in b.turns])
                        if len(a.turns) == 1 and a.turns != b.turns:
                            changed.add(a.queries[0].kind)
                        for k, texts in words(code).items():
                            if k.startswith(("exclude_", "does_")):
                                self.assertNotIn(texts[0], a.text)
                    expected = {"space": {"left", "right"}, "visit": {"first_out", "last_out"},
                                "circuit": {"earliest"}, "dependency": set()}[domain]
                    self.assertEqual(changed, expected if split == "train" else set())
                    self.assertFalse(any(p["axis"].startswith(("exclude", "polarity_")) for p in selected(batch)))
                    controls = list(extra_pairs(batch))
                    if split != "probe":
                        self.assertFalse(controls)
                        continue
                    outcomes = {p["changed"] for p in controls}
                    self.assertEqual(outcomes, {False} if domain == "circuit" else {False, True})
                    if domain == "dependency":
                        self.assertEqual({p["axis"] for p in controls}, {"polarity_first_wins", "polarity_winner"})
                    else:
                        self.assertEqual({p["axis"] for p in controls}, {"exclude"})
                    for p in controls:
                        for side in ("left", "right"):
                            validate(code, p[side]["messages"])

    def test_primary_exports_match_before_equivalent_readings(self):
        # #594, commit 18a3a491. Five draws include every event form and the
        # sorted RNG selections on both sides of the new axes.
        expected = {
            "valid": ("a90db7ae8944b24eacaacd5b44d082fc8d1cb45f4f8bd2f51b9b15acab25cf1e",
                      "9bc41cae7dcab71406832ad72127f5aed359ca62942fc7b38c0812b651af56aa"),
            "probe": ("6b0e1af929078921347ad0009c2bb5e11696d90a6cfa32b8121bf642a2608171",
                      "e304050ed1af95bf8d37f33713762e2f0a8d6987ee130e3c85bde681433ee7f2"),
        }
        for split, signatures in expected.items():
            chats, pairs, extras = io.StringIO(), io.StringIO(), io.StringIO()
            for code in CODES:
                for domain in ("dependency", *equivalent.COMPARISONS):
                    measure(islice(stream(code, domain, 7, split), 5), chats, pairs, extras)
            for data, signature in zip((chats, pairs), signatures, strict=True):
                self.assertEqual(hashlib.sha256(data.getvalue().encode()).hexdigest(), signature)
            # Per probe family, 4 dependency, 2 space, 2 visit and 1 circuit.
            self.assertEqual(len(extras.getvalue().splitlines()), len(CODES)*5*9 if split == "probe" else 0)

    def test_new_circuit_questions_match_french_wiring(self):
        batch = next(islice(stream("fr", "circuit", 3), 1, None))
        question = next(c.turns[0][0] for c in batch.cases if c.queries[0].kind == "earliest")
        self.assertIn("ne s'est pas allumée", question)
        pair, = extra_pairs(next(stream("fr", "circuit", 7, "probe")))
        prompts = [pair[s]["messages"][0]["content"] for s in ("left", "right")]
        self.assertTrue(any("dernière lampe à s'allumer" in p for p in prompts))
        self.assertTrue(all("’" not in p for p in prompts))
