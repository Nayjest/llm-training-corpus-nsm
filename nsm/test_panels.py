"""Verify panel splits, complete contrasts, text replay and reduced-input shortcuts."""
from collections import Counter, defaultdict
from itertools import product
import unittest

from nsm.contrast import measure, selected
from nsm.core.contrast import panels
from nsm.core.contrast.panel_read import LEX, solve
from nsm.core.contrast.surface import CODES
from nsm.core.contrast.world import Family


class Panels(unittest.TestCase):
    def test_graph(self):
        links = [(0, 1, 1), (2, 1, 1)]
        self.assertEqual(panels.propagate(links, 2, 1, 0), 1)
        self.assertEqual(panels.propagate(links, 2, 1, 1), 0)
        self.assertEqual(panels.propagate(links, 2, 1, 3), 2)
        with self.assertRaisesRegex(ValueError, "contradiction"):
            panels.propagate(links + [(2, 0, 1)], 0, 0, 2)

    def test_splits_are_fixed_across_seeds_and_languages(self):
        self.assertEqual(set(LEX), set(CODES))
        self.assertTrue(set(panels.VALID).isdisjoint(panels.PROBE))
        self.assertNotIn(panels.HELD, panels.TRAIN)
        for split in ("train", "valid"):
            with self.assertRaises(ValueError):
                next(panels.batches("en", panels.HELD, 0, split))
        for code, task in product(LEX, panels.PLANS):
            batch = next(panels.batches(code, task, 5, "probe"))
            self.assertEqual(batch.family.split, "probe")
            self.assertIn(batch.family.key[1], panels.PROBE)
            for case in batch.cases:
                self.assertEqual(Family.from_record(case.record()).split, "probe")
                reverse = panels.story(code, batch.family.members[case.member], reverse=True)
                self.assertNotEqual(case.story, reverse)
                self.assertEqual(solve(code, reverse, case.turns[0][0]), case.turns[0][1])
            if task != panels.HELD:
                earlier = next(panels.batches(code, task, 8, "valid"))
                self.assertIn(earlier.family.key[1], panels.VALID)

    def test_training_balance_and_no_name_shortcut(self):
        seen = set()
        for task in panels.TRAIN:
            labels = Counter()
            partial = defaultdict(Counter)
            for batch in panels.batches("en", task, 19):
                self.assertEqual(batch.family.split, "train")
                self.assertNotIn(batch.family.key[1], panels.PROBE + panels.VALID)
                for case in batch.cases:
                    prompt = case.messages[0]["content"]
                    self.assertNotIn(prompt, seen)
                    seen.add(prompt)
                    answer = case.turns[0][1]
                    labels[answer] += 1
                    *rules, observation, question = prompt.splitlines()
                    for reduced in (question, (observation, question), (*rules, question)):
                        partial[reduced][answer] += 1
            n = 3 if task == "panel-partial" else 2
            self.assertEqual(sorted(labels.values()), [432//n]*n)
            for counts in partial.values():
                self.assertEqual(n*max(counts.values()), sum(counts.values()))
        self.assertEqual(len(seen), 3024)

    def test_active_inactive_and_switched_observation(self):
        for task in panels.PLANS:
            batch = next(panels.batches("uk", task, 11, "probe"))
            self.assertTrue(measure([batch])["families"])
            self.assertEqual({row["changed"] for row in selected(batch)}, {True, False})
            for pair in batch.pairs():
                trace = batch.family.members[pair.left.member]
                gold, = trace.answers.values()
                if pair.axis == "observation":
                    self.assertEqual(pair.changed, gold != 2)
                elif pair.axis.startswith("link-"):
                    j = int(pair.axis[-1])-1
                    if len(trace.events) > 1:
                        expected = j >= 2 or j == trace.events[0].args[0]
                    elif task == "panel-partial":
                        q = int(pair.left.member[1])
                        expected = q != 2 and j <= q
                    elif task == "panel-select":
                        q = int(pair.left.member[1])
                        expected = j == q
                    else:
                        expected = True
                    self.assertEqual(pair.changed, expected)
                elif pair.axis == "mention":
                    self.assertFalse(pair.changed)
                else:
                    self.assertEqual(pair.changed, trace.facts[0] != trace.facts[1])

    def test_selector_and_held_composition(self):
        # A fixed choice of either candidate succeeds on every agreement.
        # On disagreements it must fail half the time, as must using the
        # final branch alone across the entire grid.
        for task in ("panel-select", "panel-exception", "panel-change", panels.HELD):
            for part in (("probe",) if task == panels.HELD else ("train", "valid", "probe")):
                for batch in panels.batches("en", task, 0, part):
                    grid = list(batch.family.members.values())
                    last = Counter()
                    disagree = Counter()
                    for trace in grid:
                        x, y, z = (link.args[2] for link in trace.facts)
                        bit = trace.events[-1].args[1]
                        value, = trace.answers.values()
                        last[bit ^ z == value] += 1
                        if x != y:
                            disagree[bit ^ y == value] += 1
                        # The common branch is visible at train time, but
                        # deleting it can affect the answer only in the probe.
                        if task != "panel-select":
                            mode = trace.events[0].args[0]
                            direction, = trace.answers
                            direct = panels.propagate([trace.facts[mode].args],
                                                      *trace.events[-1].args, direction.args[0])
                            self.assertEqual(direct, 2 if task == panels.HELD else value)
                    self.assertEqual(last[True], len(grid)//2)
                    self.assertEqual(disagree, {True: len(grid)//4, False: len(grid)//4})

    def test_visible_information_and_contradiction(self):
        batch = panels.render("en", panels.family("panel-partial", "ABCDE"))
        first = batch.cases[0]
        question = first.turns[0][0]
        story = first.story
        self.assertEqual(solve("en", story, question), "Up.")
        self.assertEqual(solve("en", story.replace("Arrow A points", "Arrow C points"), question), "Unknown.")
        self.assertEqual(solve("en", story.replace("A and D point in the same direction",
                                                   "A and D point in opposite directions"), question), "Down.")
        with self.assertRaises(ValueError):
            solve("en", story.replace("A and D", "D and D"), question)
        with self.assertRaises(ValueError):
            solve("en", story.replace("Arrow A points up.", ""), question)
        contradiction = "Arrows A and D point in opposite directions.\nArrow A points up."
        with self.assertRaisesRegex(ValueError, "contradictory"):
            solve("en", story.replace("Arrow A points up.", contradiction), question)
