"""Theories told in English: their rules become rules (laws), statements are judged under
an open or a closed world, and abduction finds the missing fact. The theories here are our
own; ProofWriter itself is scored by proofwriter.py (set PROOFWRITER to check it here)."""

import os
import unittest
from pathlib import Path

import kg as kgmod
import proofwriter

KG = kgmod.KG()

ZOO = ("The lion is big. The lion eats the goat. The goat is not angry. The bear sees the lion. "
       "If something eats the goat then it is fed. Big, fed things are calm. "
       "If something sees the lion and it is not calm then it chases the lion.")


def theory(text, open_world):
    store, unread = proofwriter.read_theory(KG, text, open_world)
    assert not unread, unread
    return store


class Reading(unittest.TestCase):
    def test_rules_become_laws(self):
        store = theory("Anne is kind. If someone is kind then they are calm. All calm people are quiet.", True)
        self.assertEqual(len(store.laws), 2)
        self.assertEqual(KG.ask("Anne is quiet.", store), "True")

    def test_the_grammar_reads_lists_and_names(self):
        store = theory("The bald eagle is young. If something is young, round and not big then it is "
                       "green. The bald eagle is round.", False)
        self.assertEqual(KG.ask("The bald eagle is green.", store), "True")

    def test_an_unknown_verb_is_not_read(self):
        store, unread = proofwriter.read_theory(KG, "The cat juggles the dog.", True)
        self.assertEqual(unread, ["The cat juggles the dog."])


class Worlds(unittest.TestCase):
    def test_open_world(self):
        store = theory(ZOO, True)
        self.assertEqual(KG.ask("The lion is calm.", store), "True")
        self.assertEqual(KG.ask("The goat is angry.", store), "False")
        self.assertEqual(KG.ask("The goat is calm.", store), "Unknown")
        self.assertEqual(KG.ask("The bear does not chase the lion.", store), "Unknown")

    def test_closed_world(self):
        store = theory(ZOO.replace("The goat is not angry. ", ""), False)
        self.assertEqual(KG.ask("The lion is calm.", store), "True")
        self.assertEqual(KG.ask("The bear is calm.", store), "False")
        self.assertEqual(KG.ask("The bear is not calm.", store), "True")
        self.assertEqual(KG.ask("The bear chases the lion.", store), "True")     # because it is not calm
        self.assertEqual(KG.ask("The lion chases the lion.", store), "False")

    def test_a_rule_of_nots_alone(self):
        store = theory("Bob is kind. If Anne is not red and Anne is not green then Anne is smart.", False)
        self.assertEqual(KG.ask("Anne is smart.", store), "True")

    def test_a_rule_that_contradicts_itself_has_no_reading(self):
        with self.assertRaises(ValueError):
            theory("Bob is kind. If someone is kind and not red then they are red.", False)

    def test_a_later_fact_withdraws_a_conclusion(self):
        store = theory("Bob is kind. If someone is kind and not tired then they are happy.", False)
        self.assertEqual(KG.ask("Bob is happy.", store), "True")
        KG.hear(store, "Bob is tired.")
        self.assertEqual(KG.ask("Bob is happy.", store), "False")


class Proofs(unittest.TestCase):
    def test_a_proof_is_the_rules_used(self):
        store = theory("The cat likes the dog. If something likes the dog then it is kind. "
                       "Kind things are calm.", True)
        self.assertEqual(KG.ask("The cat is calm.", store), "True")
        st, fact = proofwriter.proved(KG)
        depth, lines = proofwriter.proof(st, fact, store.said)
        self.assertEqual(depth, 2)
        self.assertIn("Kind things are calm.", lines[0])
        self.assertIn("(told)", lines[-1])


class Abduction(unittest.TestCase):
    QUESTION = "What one fact would make it true that {}?"

    def test_the_missing_fact(self):
        store = theory("Fiona is round. Smart, round things are nice. Red things are nice. "
                       "If something is red and nice then it is cold.", True)
        ask = lambda q: KG.ask(self.QUESTION.format(q), store)             # noqa: E731
        self.assertEqual(ask("Fiona is nice"), "so fiona is red, so fiona is smart")
        self.assertEqual(ask("Fiona is cold"), "so fiona is red")
        self.assertIsNone(ask("Fiona is blue"))                           # no rule concludes it

    def test_a_fact_that_would_contradict_is_no_answer(self):
        store = theory("Bob is not round. If something is nice then it is cold. "
                       "If something is furry then it is cold. If something is nice then it is round.", True)
        self.assertEqual(KG.ask(self.QUESTION.format("Bob is cold"), store), "so bob is furry")

    def test_the_supposition_leaves_the_theory_as_it_was(self):
        store = theory("Red things are nice.", True)
        KG.ask(self.QUESTION.format("Fiona is nice"), store)
        self.assertEqual(KG.ask("Fiona is red.", store), "Unknown")


@unittest.skipUnless(os.environ.get("PROOFWRITER"),
                     "set PROOFWRITER to the folder of proofwriter-dataset-V2020.12.3")
class ProofWriter(unittest.TestCase):
    def test_depth_5_dev(self):
        folder = Path(os.environ["PROOFWRITER"])
        for world in ("CWA", "OWA"):
            by, fails, unread, bad = proofwriter.run(KG, folder / world / "depth-5" / "meta-dev.jsonl", limit=60)
            self.assertFalse(fails, fails[:3])
            self.assertFalse(unread)

    def test_abduction_dev(self):
        folder = Path(os.environ["PROOFWRITER"])
        by, tp, fp, fn, fails = proofwriter.run_abduct(KG, folder / "OWA" / "depth-5" / "meta-abduct-dev.jsonl", 40)
        self.assertFalse(fails, fails[:3])


if __name__ == "__main__":
    unittest.main()
