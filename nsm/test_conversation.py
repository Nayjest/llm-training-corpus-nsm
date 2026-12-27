"""python -m unittest nsm.test_conversation

Conversations switch topic: two or three records of other types, two in
a row never of one type, at most one a text; most open with a greeting
and many close with thanks or goodbye. The full split is `nsm.validate`'s
(`conversing`); here the draw and what a conversation says.
"""

from __future__ import annotations

import unittest

from nsm.concepts import IDS, level_of
from nsm.core import conversation
from nsm.core.realize import Language


class Conversations(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.made = conversation.made()

    def test_topics_switch(self) -> None:
        for c in self.made:
            kinds = [k for k, _ in c.topics]
            self.assertIn(len(kinds), (2, 3))
            self.assertTrue(all(a != b for a, b in zip(kinds, kinds[1:])), kinds)
            self.assertLessEqual(sum(k in conversation.TEXTS for k in kinds), 1)
        self.assertEqual({k for c in self.made for k, _ in c.topics}, set(conversation.TOPICS))

    def test_greetings_and_closers(self) -> None:
        n = len(self.made)
        self.assertTrue(0.45 * n < sum(c.opening is not None for c in self.made) < 0.75 * n)
        self.assertTrue(0.35 * n < sum(c.closing is not None for c in self.made) < 0.65 * n)

    def test_a_conversation_tells_its_parts_and_says_them(self) -> None:
        lang = Language.load("uk")
        drawn = conversation.topics(lang)
        for c, text in conversation.records(lang)[:60]:
            for kind, _, part in conversation.parts(lang, c, drawn)[:c.switch or None]:
                self.assertIn(part, text)
            for *_, told in conversation.switched(lang, c):
                self.assertIn(told, text)
            self.assertGreaterEqual(level_of(IDS["conversation"](c)),
                                    max((level_of(IDS[k](r)) for k, r in c.said
                                         if k in IDS), default=0))


class Recall(unittest.TestCase):
    """A question about the chat itself, answered from the turns before it."""

    def test_each_kind_answers_from_the_turns(self) -> None:
        lang = Language.load("uk")
        kinds = set()
        for c, text in conversation.records(lang):
            if not c.recall or c.switch:      # in the other language: `validate.conversing` reads it
                continue
            kinds.add(c.recall)
            lines = text.split("\n")
            at = max(i for i, line in enumerate(lines) if line.startswith("> ")
                     and any(line == f"> {a}" for a, _ in lang.conversation[c.recall]))
            asks = [line[2:] for line in lines[:at] if line.startswith("> ")]
            inner = str.maketrans(dict(lang.conversation["inner"]))
            if c.recall == "repeat":
                self.assertEqual(lines[at + 1], lines[at - 1])
            elif c.recall == "asked":
                self.assertIn(asks[-1].translate(inner).rstrip("?."), lines[at + 1])
            elif c.recall == "before":
                self.assertIn(asks[-2].translate(inner).rstrip("?."), lines[at + 1])
            elif c.recall == "said":
                self.assertIn(lines[at - 1][2:].translate(inner).rstrip("."), lines[at + 1])
            elif c.recall == "count":
                from nsm.core import arithmetic
                topics = asks[1:] if c.opening else asks      # «Привіт!» is no question
                self.assertEqual(lines[at + 1], f"< {arithmetic.number(lang, len(topics)).capitalize()}.")
                self.assertFalse(c.opening and c.opening.opener)
        self.assertEqual(kinds, set(conversation.RECALLS))


if __name__ == "__main__":
    unittest.main()
