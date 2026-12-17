"""python -m unittest nsm.test_euphony

The euphony skips a rule's regex where the text lacks a literal that
every match needs (`_guard` in core/realize.py). The skip is safe only
if the literals are truly needed: a rule whose regex matches is never
skipped. A repeat ends a literal prefix: «ab+c» needs «ab» and «c», not
«abc», since it matches «abbc».
"""

from __future__ import annotations

import random
import re
import unittest

from nsm.core.realize import Language, _guard

# Patterns with repeats and branches inside groups and lookaheads, where a
# literal prefix must stop.
CRAFTED = ("x(?=b+c)", "(ab+c)", "(?:ab+c|d)e", "y (?=(?:ab)+c)", "(a+b)", "q(?=a{2,3}b)",
           "(?:ab*|c)d", "a(?=(?:b|cd+)e)", "(?:x(?:ab)+|y)z", "(?>ab+)c", "a(?:b|c)+d")
TRIES = 1500


def allowed(guard: tuple[tuple[str, ...], ...], text: str) -> bool:
    """Whether `_euphonic` runs the rule on `text`."""
    return all(any(word in text for word in clause) for clause in guard)


class Guard(unittest.TestCase):

    def test_a_repeat_ends_the_prefix(self):
        for pattern, text in (("x(?=b+c)", "xbbc"), ("(ab+c)", "abbc"), ("(?:ab+c|d)e", "abbce"),
                              ("y (?=(?:ab)+c)", "y ababc"), ("q(?=a{2,3}b)", "qaaab")):
            found = re.compile(pattern)
            self.assertTrue(found.search(text))
            self.assertTrue(allowed(_guard(found), text), (pattern, text, _guard(found)))

    def test_a_rule_that_matches_is_never_skipped(self):
        rules = [*CRAFTED, *(p for code in Language.available() for p, _ in Language.load(code).euphony)]
        rng = random.Random(0)
        for pattern in rules:
            found = re.compile(pattern)
            guard = _guard(found)
            # the guard's letters, the pattern's own and a space: texts
            # that come close to a match and often make one
            letters = sorted({c for clause in guard for word in clause for c in word}
                             | {c for c in pattern if c.isalpha()} | {" "})
            for _ in range(TRIES):
                text = "".join(rng.choice(letters) for _ in range(rng.randint(1, 14)))
                if found.search(text):
                    self.assertTrue(allowed(guard, text), (pattern, text, guard))


if __name__ == "__main__":
    unittest.main()
