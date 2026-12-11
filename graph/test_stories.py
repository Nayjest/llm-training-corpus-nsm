"""Time, change and revision as data: stories heard sentence by sentence.

    python test_stories.py
    BABI=path/to/tasks_1-20_v1-2/en python test_stories.py     # also the bAbI test sets
"""
import os
import random
import unittest
from pathlib import Path

from babi import run
from kg import KG, Knowledge, load, parse

HERE = Path(__file__).resolve().parent
OWN = HERE / "scenarios" / "babi_format"

KG_ = KG()
DEFAULTS = KG(load(extra=[HERE / "knowledge_more" / "defaults.kg"]))


def tell(kg, lines, s=None):
    s = s or kg.story()
    out = [kg.hear(s, x) for x in lines]
    return s, out


class Defaults(unittest.TestCase):
    def test_a_bird_flies_until_it_is_a_penguin(self):
        kg = DEFAULTS
        s, out = tell(kg, ["Tweety is a bird.", "Can Tweety fly?"])
        self.assertEqual(out[-1], "yes")
        tell(kg, ["Tweety is a penguin."], s)
        self.assertIn(("can", ("world", "tweety", "fly")), [k for k, _ in s.revised])
        self.assertEqual(kg.hear(s, "Can Tweety fly?"), "no")

    def test_taking_back_the_exception_restores_the_default(self):
        kg = DEFAULTS
        s, _ = tell(kg, ["Tweety is a bird.", "Tweety is dead."])
        self.assertEqual(kg.hear(s, "Can Tweety fly?"), "no")
        dead = [a for a, _ in s.query("trait", None, "tweety", "dead")][0]
        kg.withdraw(s, "trait", *dead)
        self.assertEqual(kg.hear(s, "Can Tweety fly?"), "yes")

    def test_revision_in_plain_rules(self):
        kb = Knowledge()
        parse("""
rule birds-fly:
  if   bird ?x
       not abnormal ?x
  then flies ?x
rule penguins:
  if   penguin ?x
  then abnormal ?x
""", "test", kb)
        kg = KG(kb)
        s = kg.session("fact bird tweety")
        self.assertTrue(s.query("flies", "tweety"))
        kg.tell(s, "fact penguin tweety")
        self.assertFalse(s.query("flies", "tweety"))
        (fact, (rule, used)), = s.revised
        self.assertEqual((fact[0], rule), ("flies", "birds-fly"))
        kg.withdraw(s, "penguin", "tweety")
        self.assertTrue(s.query("flies", "tweety"))


class Stories(unittest.TestCase):
    def test_own_bAbI_format_stories(self):
        for f in sorted(OWN.glob("*.txt")):
            right, asked, unread, fails = run(KG_, f.read_text(encoding="utf-8"))
            self.assertFalse(unread, f.name)
            self.assertEqual(right, asked, f"{f.name}: {[x[1:] for x in fails]}")

    def test_taking_back_a_sentence_moves_her_back(self):
        s, out = tell(KG_, ["Mary went to the kitchen.", "Mary went to the garden.", "Where is Mary?"])
        self.assertEqual(out[-1], "garden")
        (t, *rest), = [a for a, _ in s.query("move", None, "mary", "went", "garden")]
        KG_.withdraw(s, "move", t, *rest)
        self.assertEqual(KG_.hear(s, "Where is Mary?"), "kitchen")

    def test_unknown_sentence_is_not_understood(self):
        s = KG_.story()
        self.assertIsNone(KG_.hear(s, "The weather was lovely all week."))


@unittest.skipUnless(os.environ.get("BABI"), "set BABI to the folder of the bAbI tasks (tasks_1-20_v1-2/en)")
class BAbI(unittest.TestCase):
    """The 20 bAbI test sets, 1000 questions each. Two questions of task 5 are left: their
    answer is an earlier giving between the same two people, where 11 other such
    questions in the set take the latest."""

    def test_babi_test_sets(self):
        files = sorted(Path(os.environ["BABI"]).glob("qa*_test.txt"))
        self.assertEqual(len(files), 20)
        for f in files:
            right, asked, unread, fails = run(KG_, f.read_text(encoding="utf-8"))
            self.assertFalse(unread, f.name)
            self.assertGreaterEqual(right, asked - (2 if f.name.startswith("qa5_") else 0),
                                    f"{f.name}: {[x[1:] for x in fails[:3]]}")


class AgainstASimulator(unittest.TestCase):
    """Random stories, answered by the rules and by a few lines of Python that track the
    world directly. The Python is here only to check the rules."""

    PEOPLE = ["mary", "john", "daniel", "sandra"]
    PLACES = ["kitchen", "garden", "office", "hallway", "bathroom", "bedroom"]
    THINGS = ["apple", "milk", "football"]

    def test_random_stories(self):
        rnd = random.Random(7)
        checked = 0
        for _ in range(20):
            s = KG_.story()
            where, has, past = {}, {}, {o: [] for o in self.THINGS}
            for _ in range(60):
                p = rnd.choice(self.PEOPLE)
                r = rnd.random()
                if r < 0.5 or p not in where:
                    where[p] = rnd.choice(self.PLACES)
                    KG_.hear(s, f"{p.title()} {rnd.choice(['went', 'moved', 'journeyed'])} to the {where[p]}.")
                elif r < 0.7:
                    free = [o for o in self.THINGS if o not in has]
                    if not free:
                        continue
                    o = rnd.choice(free)
                    has[o] = p
                    KG_.hear(s, f"{p.title()} {rnd.choice(['got', 'took', 'grabbed'])} the {o} there.")
                elif r < 0.85:
                    mine = [o for o, w in has.items() if w == p]
                    if not mine:
                        continue
                    o = mine[0]
                    del has[o]
                    KG_.hear(s, f"{p.title()} {rnd.choice(['dropped', 'discarded'])} the {o}.")
                else:
                    mine = [o for o, w in has.items() if w == p]
                    others = [x for x in where if x != p]
                    if not mine or not others:
                        continue
                    other = rnd.choice(others)
                    has[mine[0]] = other
                    KG_.hear(s, f"{p.title()} gave the {mine[0]} to {other.title()}.")
                for o in self.THINGS:              # where each thing is after this sentence
                    if o in has and has[o] in where:
                        loc = where[has[o]]
                    else:
                        loc = past[o][-1] if past[o] else None
                    past[o].append(loc)
                for x in self.PEOPLE:
                    if x in where:
                        self.assertEqual(KG_.hear(s, f"Where is {x.title()}?"), where[x])
                        checked += 1
                for o in self.THINGS:
                    if past[o][-1]:
                        self.assertEqual(KG_.hear(s, f"Where is the {o}?"), past[o][-1])
                        here, want = past[o][-1], None
                        for a, b in zip(past[o], past[o][1:]):
                            if b == here and a and a != here:
                                want = a
                        got = KG_.hear(s, f"Where was the {o} before the {here}?")
                        self.assertEqual(got, want, f"{o} {past[o]}")
                        checked += 2
        self.assertGreater(checked, 1000)


if __name__ == "__main__":
    unittest.main()
