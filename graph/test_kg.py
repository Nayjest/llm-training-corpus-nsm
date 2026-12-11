"""Tests for kg.py: the engine knows no capability; the .kg files do.

    python graph/test_kg.py
"""

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from kg import CTX, KG, WORLD, Knowledge, evaluate, load, parse, proof

HERE = Path(__file__).resolve().parent
MORE = HERE / "knowledge_more"
BASE = KG()


def with_file(name: str) -> KG:
    return KG(load(extra=[MORE / name]))


class Corpus(unittest.TestCase):
    def test_all_arithmetic_questions(self):
        with redirect_stdout(io.StringIO()):
            score = evaluate(BASE)
        answered = sum(s[0] for s in score.values())
        right = sum(s[1] for s in score.values())
        total = sum(s[2] for s in score.values())
        self.assertEqual((answered, right), (total, total))


class Numbers(unittest.TestCase):
    def test_beyond_the_corpus(self):
        for q, a in [
            ("What is four hundred and twelve minus three hundred and eighty-nine?", "Twenty-three."),
            ("How much is twelve times twelve?", "One hundred and forty-four."),
            ("What is one hundred and forty-four divided by twelve?", "Twelve."),
            ("Which is greater, two hundred and one or one hundred and ninety-nine?", "Two hundred and one."),
            ("Is four hundred and eight an even or an odd number?", "Even."),
            ("What is a hundred and five plus ninety-nine?", "Two hundred and four."),
        ]:
            self.assertEqual(BASE.ask(q), a, q)

    def test_no_answer_rather_than_a_wrong_one(self):
        for q in [
            "What is five minus nine?",                         # below zero: not known
            "What is seven divided by two?",                    # not a whole number
            "What is seven divided by zero?",
            "What is nine hundred and ninety-nine plus one?",   # no words for a thousand yet
            "What is seventy-four plus banana?",
            "What is the capital of France?",
        ]:
            self.assertIsNone(BASE.ask(q), q)

    def test_provenance(self):
        why = "\n".join(BASE.why("What is seventy-four plus nineteen?"))
        for rule in ("add-answer", "sum-column", "read-number", "say-tens-ones"):
            self.assertIn(rule, why)


class Reflection(unittest.TestCase):
    def test_horizontal(self):
        for q, a in [
            ("Reflect box horizontally.", "xod"),
            ("Reflect 2023 horizontally.", "ƐƧ0Ƨ"),
            ("What does SALE look like in a mirror?", "Ǝ⅃AƧ"),
            ("Reflect (pq) horizontally.", "(pq)"),
        ]:
            self.assertEqual(BASE.ask(q), a, q)

    def test_no_mirror_image_no_answer(self):
        self.assertIsNone(BASE.ask("Reflect bad horizontally."))     # 'a' has no mirror image here


class NewCapabilitiesAreData(unittest.TestCase):
    """Each capability below is one file in knowledge_more/; kg.py is the same for all."""

    CASES = {
        "backwards.kg": [("Write hello backwards.", "olleh")],
        "upside_down.kg": [("Turn hello upside down.", "ollǝɥ"), ("Turn 69 upside down.", "69")],
        "vertical.kg": [("Reflect bow vertically.", "pom"), ("Reflect DECK vertically.", "DECK")],
        "mirror_four.kg": [("Reflect 1481 horizontally.", "18ᔨ1")],
        "alphabet.kg": [("What letter comes after q?", "r"), ("What letter comes before Q?", "p")],
        "counting.kg": [("What number comes after ninety-nine?", "One hundred."),
                        ("What number comes before one hundred?", "Ninety-nine.")],
    }

    def test_unknown_without_the_file_known_with_it(self):
        for name, cases in self.CASES.items():
            kg = with_file(name)
            for q, a in cases:
                self.assertIsNone(BASE.ask(q), f"{q} answered without {name}")
                self.assertEqual(kg.ask(q), a, f"{q} with {name}")

    def test_still_abstains(self):
        self.assertIsNone(with_file("alphabet.kg").ask("What letter comes after z?"))
        self.assertIsNone(with_file("counting.kg").ask("What number comes before zero?"))
        self.assertIsNone(with_file("vertical.kg").ask("Reflect bed vertically."))

    def test_old_capabilities_unharmed(self):
        kg = KG(load(extra=sorted(MORE.glob("*.kg"))))
        self.assertEqual(kg.ask("What is seventy-four plus nineteen?"), "Ninety-three.")
        self.assertEqual(kg.ask("Reflect box horizontally."), "xod")
        self.assertEqual(kg.ask("Write box backwards."), "xob")


def tiny(text: str) -> KG:
    """A kernel with only the given knowledge."""
    kb = Knowledge()
    parse(text, "test", kb)
    return KG(kb)


class Kernel(unittest.TestCase):
    """The three primitives added for the card reasoning, on toy knowledge."""

    def test_weights_multiply_along_a_chain_and_the_best_chain_wins(self):
        kg = tiny("""
fact parent ann bob @0.9
fact parent bob cid @0.8
fact parent ann cid @0.5
rule ancestor:
  if   parent ?a ?b
  then ancestor ?a ?b
rule ancestor-up (0.9):
  if   parent ?a ?b
       ancestor ?b ?c
  then ancestor ?a ?c
""")
        (_, w), = kg.base.query("ancestor", "ann", "cid")
        self.assertAlmostEqual(w, 0.648)          # 0.9 × 0.9 × 0.8 beats the direct 0.5

    def test_soft_rule_scores_the_parts_it_finds(self):
        kg = tiny("""
fact has tom fur
fact has tom tail
fact does tom purrs
rule cat min 0.6:
  part 1
       has ?x fur
  part 1
       has ?x tail
  part 2
       does ?x purrs
  part 2
       does ?x meows
  then cat ?x
""")
        (_, w), = kg.base.query("cat", "tom")
        self.assertAlmostEqual(w, 4 / 6)
        self.assertEqual(tiny("""
fact has rex fur
rule cat min 0.6:
  part 1
       has ?x fur
  part 2
       does ?x meows
  then cat ?x
""").base.query("cat", None), [])

    def test_maybe_that_is_there_must_fit(self):
        rule = """
rule owns-dog min 0.5:
  part 1
       pet ?x ?p
       dog ?p
  maybe 0.5
       of ?p ?o
       same ?o ?x
  then owns ?x ?p
"""
        own = tiny("fact pet ann rex\nfact dog rex\nfact of rex ann\n" + rule).base.query("owns", None, None)
        unknown = tiny("fact pet ann rex\nfact dog rex\n" + rule).base.query("owns", None, None)
        other = tiny("fact pet ann rex\nfact dog rex\nfact of rex bob\n" + rule).base.query("owns", None, None)
        self.assertEqual([w for _, w in own], [1.0])
        self.assertEqual([w for _, w in unknown], [0.5])      # not said: a penalty
        self.assertEqual(other, [])                            # said otherwise: no match

    def test_a_supposition_sees_the_world_and_keeps_its_own(self):
        kg = tiny("""
fact parent ann bob
rule grandparent:
  if   parent ?a ?b
       parent ?b ?c
  then grandparent ?a ?c
""")
        store = kg.session()
        kg.suppose(store, "if-bob-had-a-child", "fact parent bob cid\n")
        self.assertEqual(store.query("grandparent", None, None), [])
        self.assertEqual(store.query("grandparent", None, None, ctx="if-bob-had-a-child"),
                         [(("ann", "cid"), 1.0)])
        kg.tell(store, "fact parent ann dan\n")                # the world changes later:
        self.assertTrue(store.query("parent", "ann", "dan", ctx="if-bob-had-a-child"))   # seen there too

    def test_arithmetic_works_inside_a_supposition(self):
        store = BASE.session()
        BASE.suppose(store, "s", "fact needsum num:2 num:4\n")
        self.assertTrue(store.query("plusnum", "num:2", "num:4", None, ctx="s"))
        self.assertFalse(store.query("plusnum", "num:2", "num:4", None))



class LookingInside(unittest.TestCase):
    """The read-only helpers the explorer's Graph pages use: they explain, and change nothing."""

    FAMILY = """facts parent: tom anna | anna ben

rule grandparent:
  if   parent ?x ?y
       parent ?y ?z
  then grandparent ?x ?z

rule answer-grandparent:
  if   grandparent-of ?q ?z
       grandparent ?x ?z
  then say ?q 1 ?x

ask "Who is a grandparent of {z:id}?" => grandparent-of z
"""

    def test_rules_and_templates_know_their_line(self):
        kg = tiny(self.FAMILY)
        self.assertEqual([(r.name, r.line) for r in kg.kb.rules], [("grandparent", 3), ("answer-grandparent", 8)])
        self.assertEqual(kg.kb.templates[0].line, 13)

    def test_proof_is_a_tree_down_to_what_was_given(self):
        kg = tiny(self.FAMILY)
        self.assertEqual(kg.ask("Who is a grandparent of ben?"), "Tom.")
        self.assertEqual(kg.last_template.text, "Who is a grandparent of {z:id}?")
        store, q = kg.last
        (args, _), = store.query("say", q, None, None)
        tree = proof(store, ("say", (WORLD, *args)))
        self.assertEqual(tree["rule"], "answer-grandparent")
        child = next(c for c in tree["children"] if c["fact"][0] == "grandparent")
        self.assertEqual(child["rule"], "grandparent")
        self.assertEqual({c["fact"] for c in child["children"]},
                         {("parent", (WORLD, "tom", "anna")), ("parent", (WORLD, "anna", "ben"))})
        self.assertTrue(all(c["rule"] is None for c in child["children"]))   # given, not concluded

    def test_near_names_the_condition_that_fails(self):
        kg = tiny(self.FAMILY)
        self.assertIsNone(kg.ask("Who is a grandparent of anna?"))
        store, q, _ = next(kg.read("Who is a grandparent of anna?"))
        rule = next(r for r in kg.kb.rules if r.name == "answer-grandparent")
        near = kg.near(store, rule, {"?q": q, CTX: WORLD})
        self.assertEqual(len(near["met"]), 1)
        self.assertEqual((near["failed"].pred, near["failed"].args[1:]), ("grandparent", ("?x", "anna")))
        whole = kg.near(kg.base, next(r for r in kg.kb.rules if r.name == "grandparent"), {CTX: WORLD})
        self.assertIsNone(whole["failed"])

    def test_soft_parts_score_below_the_minimum_too(self):
        kg = tiny("""
fact has rex fur
rule cat min 0.6:
  part 1
       has ?x fur
  part 2
       does ?x meows
  then cat ?x
""")
        score, b, parts = kg.soft_parts(kg.base, kg.kb.rules[0])
        self.assertAlmostEqual(score, 1 / 3)
        self.assertEqual(b["?x"], "rex")
        self.assertEqual([q for _, q in parts], [1.0, 0.0])
        self.assertEqual(kg.base.query("cat", None), [])         # nothing concluded by looking

    def test_reader_is_what_hear_uses(self):
        t, values = BASE.reader("Mary went to the kitchen.")
        self.assertEqual(values, ("Mary", "went", "kitchen"))
        self.assertEqual(t.kind, "read")
        odd = "Colourless green ideas sleep furiously."
        self.assertEqual(BASE.reader(odd), (None, None))
        self.assertIsNone(BASE.hear(BASE.story(), odd))


if __name__ == "__main__":
    unittest.main(verbosity=2)
