"""Induction: hypotheses proposed by metarules, kept or refused by examples (KG.learn).

    python test_learning.py
    CLUTRR=path/to/clutrr-emnlp python test_learning.py   # also: CLUTRR's table, learnt
"""
import os
import unittest
from pathlib import Path

from clutrr import learnt, score
from kg import KG, Knowledge, load, parse

# A toy world: things have properties; a question asks whether one has a property. The
# metarule proposes a law "whatever is ?r is ?p" from a thing that is ?r and should be ?p.
TOY = """
read "{x:id} is {p:id}." => is x p
ask "Is {x:id} {p:id}?" => is-q x p | as-is
rule yes:
  if   is-q ?q ?x ?p
       is ?x ?p
  then say ?q 1 yes
rule propose-law:
  if   is-q ?q ?x ?p
       expect ?q yes
       is ?x ?r
       differ ?r ?p
  then new ?h ?c ?d ?v
       hyp ?h
       law-if ?h ?c
       atom ?c is
       arg ?c 1 ?v
       arg ?c 2 ?r
       var ?v
       law-then ?h ?d
       atom ?d is
       arg ?d 1 ?v
       arg ?d 2 ?p
"""


def toy() -> KG:
    kb = Knowledge()
    parse(TOY, "toy", kb)
    return KG(kb)


def ex(name, *props, answer="yes"):
    return [f"{name} is {p}." for p in props], f"Is {name} nice?", answer


class Laws(unittest.TestCase):
    def test_a_law_from_examples(self):
        kg = toy()
        tried = kg.learn([ex("tom", "red", "round"), ex("bob", "red"), ex("ann", "round", answer=None)], min_support=1)
        kept = [what for kind, what, n, gained, lost, keep in tried if keep]
        self.assertEqual(len(kept), 1)
        body, head = kept[0]
        self.assertEqual([(a.pred, a.args[2]) for a in body], [("is", "red")])
        self.assertEqual([(a.pred, a.args[2]) for a in head], [("is", "nice")])
        self.assertIn("rule learnt-0:", KG.kg_text(tried))

    def test_a_law_that_breaks_more_than_it_mends_is_refused(self):
        # round would answer a, b, c but also d, e, f, which should get no answer.
        kg = toy()
        examples = [ex(n, "round", "zesty") for n in "abc"] + [ex(n, "round", answer=None) for n in "def"]
        tried = kg.learn(examples, min_support=1)
        self.assertEqual([(what[0][0].args[2], gained, lost, keep) for kind, what, n, gained, lost, keep in tried],
                         [("round", 3, 3, False), ("zesty", 3, 0, True)])

    def test_the_expectation_does_not_answer(self):
        kg = toy()
        self.assertEqual(kg._attempt([], ex("tom", "red"), expect=True)[0], False)
        self.assertEqual(kg._attempt([], ex("tom", "nice"))[0], True)


class Family(unittest.TestCase):
    """CLUTRR's composition table, learnt from a few stories of two links."""
    def setUp(self):
        kb = load()
        kb.facts = [f for f in kb.facts if f[0] != "compose"]
        self.kg = KG(kb)

    def test_learnt_from_two_link_stories(self):
        two = [(["Ann is Tom's daughter.", "Bob is Ann's son."], "Who is Bob to Tom?", "grandson"),
               (["Joe is Sue's son.", "Kim is Joe's daughter."], "Who is Kim to Sue?", "granddaughter"),
               (["Max is Eve's brother.", "Lia is Max's daughter."], "Who is Lia to Eve?", "niece"),
               (["Dan is Ivy's sister.", "Ray is Dan's son."], "Who is Ray to Ivy?", "nephew")]
        tried = self.kg.learn(two)
        self.assertEqual(sorted(what for kind, what, *_, keep in tried if keep),
                         [("compose", "child", "child", "grandchild"), ("compose", "sibling", "child", "nephew")])
        s = self.kg.story()
        self.kg.tell(s, facts=[(p, tuple(a), 1.0, "world") for kind, (p, *a), *_, keep in tried if keep])
        for x in ("Ann is Tom's daughter.", "Bob is Ann's son.", "Cal is Bob's son."):
            self.kg.hear(s, x)
        self.assertEqual(self.kg.ask("Who is Cal to Ann?", s), "grandson")
        self.assertIsNone(self.kg.ask("Who is Cal to Tom?", s))      # a great-grandson: no word for it


@unittest.skipUnless(os.environ.get("CLUTRR"), "set CLUTRR to the clutrr-emnlp folder")
class CLUTRR(unittest.TestCase):
    def test_learnt_table_answers_as_the_given_one(self):
        root = Path(os.environ["CLUTRR"])
        given = KG()
        for folder in sorted(root.glob("data_*")):
            kg = learnt(next(folder.glob("*_train.csv")), 200, out=lambda line: None)
            for path in sorted(folder.glob("*_test.csv")):
                self.assertEqual(score(kg, path)[:2], score(given, path)[:2], path)


if __name__ == "__main__":
    unittest.main()
