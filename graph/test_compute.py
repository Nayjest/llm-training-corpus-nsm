"""Numbers beyond the corpus: the same rule shapes with new numbers, sequences
no shape fits (the answer must be «no rule found»), and the corpus itself.

    python -m unittest graph.test_compute -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compute import (Calculator, answer_question, answer_sequence, evaluate,  # noqa: E402
                     fib_by_activation, induce, templates)
from engine import Engine  # noqa: E402

CALC = Calculator(Engine())
TPL = templates()


def seq(intro: str, *questions: str) -> list[str]:
    text = intro + "\n" + "\n".join("> " + q for q in questions)
    return [a for _, a in answer_sequence(text, TPL)]


class Arithmetic(unittest.TestCase):
    def test_beyond_the_corpus(self):
        cases = {  # the corpus never answers zero, a fraction, or reads «one apple»
            "What is ninety-nine minus ninety-nine?": "Zero.",
            "What is seven divided by two?": "3.5.",
            "How many apples do four apples and one apple make?": "Five apples.",
            "How much is nine times eleven?": "Ninety-nine.",
            "Which is smaller, seventy or seven?": "Seven.",
            "Is zero an even or an odd number?": "Even.",
        }
        for q, want in cases.items():
            with self.subTest(q):
                self.assertEqual(answer_question(CALC, q), want)

    def test_unreadable_question_is_not_guessed(self):
        self.assertIsNone(answer_question(CALC, "What is the square root of nine?"))


class Sequences(unittest.TestCase):
    def test_known_shapes_new_numbers(self):
        cases = [
            ("These numbers follow one rule: 1000, 1017, 1034, 1051.", ["1068.", "983."],
             "Each number is 17 more than the one before."),
            ("These numbers follow one rule: 7, 21, 63, 189.", ["567.", "Each number is three times the one before."], None),
            ("These numbers follow one rule: 2, 10, 50, 250.", ["1250.", "Each number is 5 times the one before."], None),
            ("These numbers follow one rule: 10, 13, 17, 22, 28.", ["35."], None),
            ("These numbers follow one rule: 121, 144, 169, 196.", ["225.", "100."], None),
            ("These numbers follow one rule: 4, 7, 11, 18, 29.", ["47.", "3."], None),
            ("These numbers follow one rule: 5, 15, 13, 23, 21.", ["31.", "We add 10 and -2 in turn."], None),
        ]
        for intro, want, rule in cases:
            qs = ["What number comes next?"]
            if len(want) > 1 and not want[1][0].isalpha():
                qs.append("What number would come before the first one?")
            elif len(want) > 1:
                qs.append("What rule do these numbers follow?")
            with self.subTest(intro):
                self.assertEqual(seq(intro, *qs), want)
            if rule:
                self.assertEqual(seq(intro, "What rule do these numbers follow?"), [rule])

    def test_one_wrong_new_numbers(self):
        got = seq("These numbers should follow one rule, but one of them is wrong: 100, 90, 80, 75, 60, 50.",
                  "Which number does not follow the rule?", "What should that number be?")
        self.assertEqual(got, ["75.", "70."])

    def test_letters_and_symbols(self):
        self.assertEqual(seq("These letters follow one rule: Z, X, V, T.", "Which letter comes next?"), ["R."])
        self.assertEqual(seq("These symbols follow one rule: ○ ○ ■ △ ○ ○ ■ △ ○.",
                             "Which symbol will be at position 100?"), ["△."])

    def test_no_shape_fits_no_guess(self):
        for xs in ([1, 8, 27, 64], [2, 3, 5, 7, 11, 13], [3, 1, 4, 1, 5, 9, 2, 6]):
            with self.subTest(xs):
                self.assertEqual(induce(xs), (None, None))
                intro = "These numbers follow one rule: " + ", ".join(map(str, xs)) + "."
                self.assertEqual(seq(intro, "What number comes next?"), ["No rule found."])

    def test_simplest_rule_wins(self):
        rule, _ = induce([2, 4])           # +2 and ×2 both fit two numbers: the simpler, +2
        self.assertEqual(rule.shape, "add")
        rule, _ = induce([2, 4, 8])        # a third number rules +2 out
        self.assertEqual(rule.shape, "times")


class Corpus(unittest.TestCase):
    def test_every_arithmetic_and_sequence_record(self):
        score = evaluate(verbose=0)
        ok = sum(s.get("ok", 0) for s in score.values())
        n = sum(s["n"] for s in score.values())
        self.assertEqual(ok, n)


class Activation(unittest.TestCase):
    def test_fibonacci_by_spreading_activation(self):
        self.assertEqual(fib_by_activation(12), [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89])


if __name__ == "__main__":
    unittest.main()
