"""Family relations as data: a chain of links, followed link by link (knowledge/kinship.kg).

    python test_family.py
    CLUTRR=path/to/clutrr-emnlp python test_family.py      # also CLUTRR's test sets
"""
import os
import unittest
from pathlib import Path

from clutrr import score
from kg import KG

KG_ = KG()


def story(*sentences):
    s = KG_.story()
    for x in sentences:
        assert KG_.hear(s, x) == "", x
    return s


class Family(unittest.TestCase):
    def test_two_links(self):
        s = story("Michael is Donald's father.", "Dorothy is Michael's sister.")
        self.assertEqual(KG_.ask("Who is Dorothy to Donald?", s), "aunt")

    def test_both_ways(self):
        s = story("Michael is Donald's father.", "Dorothy is Michael's sister.", "Donald is Michael's son.")
        self.assertEqual(KG_.ask("Who is Donald to Dorothy?", s), "nephew")
        self.assertEqual(KG_.ask("Who is Michael to Donald?", s), "father")

    def test_a_long_chain(self):
        s = story("Valerie is Kevin's daughter.", "Melissa is Valerie's sister.", "Scott is Melissa's son.",
                  "Lee is Scott's brother.", "Ann is Lee's sister.", "Bob is Ann's son.")
        self.assertEqual(KG_.ask("Who is Bob to Kevin?", s), None)       # a great-grandson: no word for it
        self.assertEqual(KG_.ask("Who is Ann to Kevin?", s), "granddaughter")
        self.assertEqual(KG_.ask("Who is Ann to Valerie?", s), "niece")

    def test_in_laws(self):
        s = story("Anna is Tom's daughter.", "Paul is Anna's husband.", "Rita is Paul's mother.")
        self.assertEqual(KG_.ask("Who is Paul to Tom?", s), "son-in-law")
        self.assertEqual(KG_.ask("Who is Rita to Anna?", s), "mother-in-law")

    def test_gender_unknown_no_answer(self):
        s = story("Michael is Donald's father.")
        self.assertIsNone(KG_.ask("Who is Donald to Michael?", s))      # son or daughter?

    def test_two_relations_allowed_no_answer(self):
        # Molly may be Elliott's mother or his wife's mother: the kernel does not guess.
        s = story("Marian is Elliott's wife.", "John is Marian's son.", "Molly is John's grandmother.")
        self.assertIsNone(KG_.ask("Who is Molly to Elliott?", s))
        self.assertIsNone(KG_.ask("Who is Molly to Marian?", s))        # mother, or mother-in-law
        s = story("John is Marian's son.", "Molly is John's grandmother.")
        self.assertEqual(KG_.ask("Who is Molly to Marian?", s), "mother")


@unittest.skipUnless(os.environ.get("CLUTRR"), "set CLUTRR to the clutrr-emnlp folder")
class CLUTRR(unittest.TestCase):
    def test_every_question_the_links_decide(self):
        root = Path(os.environ["CLUTRR"])
        for path in sorted(root.glob("data_*/*_test.csv")):
            ok, n, unread, kinds, fails = score(KG_, path)
            self.assertFalse(unread, path)
            self.assertEqual(ok + kinds.get("both", 0), n, f"{path}: {fails[:2]}")


if __name__ == "__main__":
    unittest.main()
