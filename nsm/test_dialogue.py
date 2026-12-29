"""Questions fixed before drawing the fresh stream. No hidden state for replay."""
from itertools import islice
import unittest

from nsm.chat import messages_of
from nsm.core.dialogue import CODES, OPS, held, safe, stream
from nsm.core.dialogue.words import MOVES, normalize, words

from nsm.core.dialogue.replay import answers


class Probes(unittest.TestCase):
    def test_order_and_direction(self):
        intro = "John had 9 apples and Mary had 6. "
        for action, a, b in [("John gave Mary 2.", "7.", "8."),
                             ("Mary gave John 2.", "11.", "4.")]:
            for x, y, expected in [("John", "Mary", [a, b]), ("Mary", "John", [b, a])]:
                prompts = [intro + action + "\nHow many does " + x + " have now?",
                           "What about " + y + "?", "And before that?"]
                self.assertEqual(answers("en", prompts), expected + ["6." if y == "Mary" else "9."])

    def test_repair(self):
        prompts = ["В Івана було 8 яблук, а в Олі — 5. Іван віддав Олі 2.\nСкільки тепер в Івана?",
                   "Ні, я про інше.", "Ні, про Олю.", "А якщо він не віддав?"]
        self.assertEqual(answers("uk", prompts),
                         ["6.", "Що саме тебе цікавить?", "7.", "5."])

    def test_history(self):
        prompts = ["In order: apple, pear, plum, cat, dog, cow, horse.\nGive me the first two.",
                   "Three more.", "In Spanish", "What did you answer first?"]
        self.assertEqual(answers("en", prompts), ["Apple, pear.", "Plum, cat, dog.",
                                                     "Ciruela, gato, perro.", "Apple, pear."])

    def test_context_changes_the_act(self):
        for other, expected in (("Mary", "4."), ("James", "Do you mean John or James?")):
            prompts = [f"John had 6 apples and {other} had 9. John gave {other} 2.\nHow many altogether?",
                       "And him?"]
            self.assertEqual(answers("en", prompts), ["15.", expected])

    def test_change_the_column(self):
        intro = "Train 1: 5 stops in 49 minutes. Train 2: 8 stops in 75 minutes.\n"
        for q, expected in [("How many stops on the first train?", ["5.", "8."]),
                            ("How many minutes on the first one?", ["49.", "75."])]:
            self.assertEqual(answers("en", [intro + q, "And the second?"]), expected)

    def test_repair_keeps_original_time(self):
        prompts = ["John had 9 apples and Mary had 6. Mary gave John 2.\nWhat did John start with?",
                   "That's not what I meant.", "No, I meant Mary."]
        self.assertEqual(answers("en", prompts), ["9.", "What would you like to know?", "6."])

    def test_sequence_and_translation(self):
        self.assertEqual(answers("uk", ["Крок однаковий: 12, 9, 6.\nЩо йде далі?",
                                        "ще два", "А далі?"]), ["3.", "0, -3.", "-6."])
        prompts = ["Here are the stops along the route: school, hospital, market.\nWhere does the route start and end?"]
        self.assertEqual(answers("en", prompts + ["And coming back?", "In Spanish"])[-1],
                         "Primera parada: mercado. Última parada: escuela.")


class Draws(unittest.TestCase):
    def test_no_shared_construction(self):
        for code in CODES:
            resources = words(code)
            self.assertEqual(resources.keys(), words(CODES[0]).keys())
            for key, size in (("languages", 6), ("words", 40), ("places", 16), ("days", 7), ("goods", 8)):
                self.assertEqual(len(set(resources[key])), size)
                self.assertEqual(len(resources[key]), size)
            probe = {normalize(resources[k][-1]) for k in MOVES}
            practice = {normalize(s) for k, v in resources.items() for s in (v[:-1] if k in MOVES else v)}
            self.assertFalse(probe & practice, code)

    def test_roundtrip_replay_and_contrasts(self):
        for code in CODES:
            for op in OPS:
                rows = list(islice(stream(code, op, 7), 12))
                self.assertEqual(rows, list(islice(stream(code, op, 7), 12)))
                self.assertNotEqual(rows, list(islice(stream(code, op, 8), 12)))
                self.assertEqual(len({case.text for case in rows}), 12)
                for case in rows:
                    self.assertFalse(held(case.scene))
                    self.assertTrue(safe(case))
                    self.assertEqual(messages_of(case.text), case.messages)
                    prompts, expected = zip(*case.turns)
                    self.assertEqual(answers(code, prompts), list(expected))
                    self.assertNotIn("{", case.text)
                for a, b in islice(stream(code, op, 17, testing=True, contrast=True), 4):
                    self.assertEqual(a.scene, b.scene)
                    self.assertTrue(held(a.scene))
                    self.assertEqual(a.focus, b.focus)
                    self.assertEqual(a.turns[a.focus][0], b.turns[b.focus][0])
                    self.assertNotEqual(a.turns[a.focus][1], b.turns[b.focus][1])
                    self.assertNotEqual(a.turns[0][0], b.turns[0][0])
                    self.assertNotIn(a.frames[a.focus+2], {r.frames[r.focus+2] for r in rows})
