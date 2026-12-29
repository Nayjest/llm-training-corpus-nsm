"""Questions fixed before drawing the fresh stream. No hidden state for replay."""
from itertools import islice
import unittest

from nsm.chat import messages_of
from nsm.core.dialogue import CODES, OPS, held, safe, stream
from nsm.core.dialogue.replay import answers, parse, requests
from nsm.core.dialogue.split import family, transfer_key
from nsm.core.dialogue.words import MOVES, normalize, words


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

    def test_resolve_person_after_clarification(self):
        story = "В Уляни було 8 яблук, а в Ганни — 5. Уляна віддала Ганні 2."
        history = [story + "\nСкільки в них разом?", "А в неї?"]
        for reply, count in (("Про Ганну.", "7."), ("Уляна.", "6.")):
            self.assertEqual(answers("uk", history + [reply]), ["13.", "Ти про Уляну чи про Ганну?", count])
        with self.assertRaises(ValueError):
            answers("uk", [history[0], "Ганна."])
        with self.assertRaises(ValueError):
            answers("uk", history + ["Про Олю."])

    def test_change_the_column(self):
        intro = "Train 1: 5 stops in 49 minutes. Train 2: 8 stops in 75 minutes.\n"
        for q, expected in [("How many stops on the first train?", ["5.", "8."]),
                            ("How many minutes on the first one?", ["49.", "75."])]:
            self.assertEqual(answers("en", [intro + q, "And the second?"]), expected)

    def test_repair_keeps_original_time(self):
        prompts = ["John had 9 apples and Mary had 6. Mary gave John 2.\nWhat did John start with?",
                   "That's not what I meant."]
        for reply in ("No, I meant Mary.", "Mary.", "For Mary."):
            self.assertEqual(answers("en", prompts + [reply]), ["9.", "What would you like to know?", "6."])

    def test_sequence_and_translation(self):
        self.assertEqual(answers("uk", ["Крок однаковий: 12, 9, 6.\nЩо йде далі?",
                                        "ще два", "А далі?"]), ["3.", "0, -3.", "-6."])
        prompts = ["Here are the stops along the route: school, hospital, market.\nWhere does the route start and end?"]
        self.assertEqual(answers("en", prompts + ["And coming back?", "In Spanish"])[-1],
                         "Primera parada: mercado. Última parada: escuela.")


class Draws(unittest.TestCase):
    def test_numeric_holdouts(self):
        self.assertEqual(transfer_key(28, 17, 15), ("transfer", 17, 28, 15))
        self.assertEqual(transfer_key(17, 28, 15), transfer_key(28, 17, 15))
        for step in range(1, 16):
            for start in range(1, step+1):
                terms = [start+i*step for i in range(7)]
                scenes = [("series", *part) for part in (terms[:3], terms[1:6], terms[6:2:-1])]
                self.assertEqual(len(set(map(family, scenes))), 1)
                self.assertEqual(len(set(map(held, scenes))), 1)

    def test_pronouns_and_openings(self):
        for code in CODES:
            vocab = words(code)
            forms = set(vocab["other_m"] + vocab["other_f"])
            depths = {"clarify": set(), "switch": set()}
            for op in depths:
                for case in islice(stream(code, op, 7), 96):
                    if case.scene[0] != "transfer":
                        continue
                    _, x, y, _ = case.scene
                    if case.frames[0] == "question":
                        first = case.turns[0][0].splitlines()[0]
                        self.assertTrue(any(noun in first for noun in vocab["goods"]), first)
                    i = case.focus
                    question, reply = case.turns[i]
                    if question in forms and case.turns[i-1][1] == f"{x+y}.":
                        self.assertEqual(reply[:-1].isdigit(), op == "switch")
                        depths[op].add(i)
            self.assertEqual(depths, {"clarify": {1, 2}, "switch": {1, 2}}, code)

    def test_substitute_stays_in_split(self):
        for testing in (False, True):
            found = 0
            for case in islice(stream("en", "what_if", 17, testing=testing), 100):
                move, fields, _ = parse("en", requests("en", "stock"), case.turns[-1][0])
                if move == "instead":
                    _, x, y, z = case.scene
                    n = int(fields["n"])
                    self.assertNotEqual(n, z)
                    self.assertEqual(held(transfer_key(x, y, n)), testing)
                    found += 1
            self.assertGreater(found, 0)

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
