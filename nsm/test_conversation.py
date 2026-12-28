"""python -m unittest nsm.test_conversation

Conversations switch topic: two or three records of other types, two in
a row never of one type, at most one a text; most open with a greeting
and many close with thanks or goodbye. The full split is `nsm.validate`'s
(`conversing`). Here we check the draw, the topics, the language of
each turn and whether the validator detects a missing switch request.
"""

from __future__ import annotations

import unittest
from unittest import mock

from nsm import shared, validate
from nsm.__main__ import one_pass
from nsm.concepts import IDS, level_of
from nsm.core import conversation, names
from nsm.core.realize import Language
from nsm.test_language import script

setUpModule, tearDownModule = shared.start, shared.stop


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

    def test_a_switch_draws_only_the_topics_after_it(self):
        lang = Language.load("en")
        chat = conversation.Conversation((("about", 0), ("clock", 3)), switch=1)
        pools = {k: [(i, f"{k} {i}") for i in range(2)] for k in conversation.TOPICS}
        with mock.patch.dict(conversation._DRAWN, clear=True), mock.patch.object(
                conversation, "_topic", side_effect=lambda lang, kind: pools[kind]) as make:
            self.assertEqual(conversation.switched(lang, chat), [("clock", 1, "clock 1", "clock 1")])
            self.assertEqual(make.call_count, 1)
            # A later full validation still gets every topic in the original order.
            all_topics = conversation.drawn_in(conversation.other(lang, chat))
            self.assertEqual(list(all_topics), list(conversation.TOPICS))
            self.assertEqual(all_topics, pools)
            self.assertEqual(make.call_count, len(pools))

    def test_a_sample_draws_only_the_requested_turns_in_their_own_languages(self):
        lang = Language.load("en")
        chat = conversation.Conversation((("clock", 3), ("meaning", 2)), switch=1)
        other = conversation.other(lang, chat)
        with mock.patch.dict(conversation._DRAWN, clear=True), mock.patch.object(
                conversation, "_draw", side_effect=[chat]) as draw, mock.patch.object(
                conversation, "_topic", side_effect=[[(1, "first")], [(2, "second")]]) as make:
            (record, text), = one_pass("conversation", lang, 1)
            self.assertEqual(draw.call_count, 1)
            self.assertEqual(make.call_args_list, [mock.call(lang, "clock"), mock.call(other, "meaning")])
            self.assertEqual(record.said, (("clock", 1), ("meaning", 2)))
            self.assertEqual(text, "first\nsecond")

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


class Switched(unittest.TestCase):
    def test_one_in_ten(self):
        made = conversation.made()
        self.assertGreater(sum(bool(c.switch) for c in made), 0.06 * len(made))
        self.assertLess(sum(bool(c.switch) for c in made), 0.14 * len(made))

    def test_asked_in_each_language_in_turn(self):
        uk = names.marked(Language.load("uk"))
        for c, text in conversation.records(uk):
            if not c.switch:
                continue
            asked = [line for line in text.split("\n") if line.startswith("> ")]
            mine = [script(q) for q in asked[:2] if script(q)]
            self.assertIn(script(asked[-1]), ("en", ""), text)
            if c.asked >= 0:
                request, reply = conversation.asking(uk, c)
                self.assertEqual((script(request), script(reply)), ("uk", "en"), text)
            self.assertTrue(mine, text)

    def test_finds_a_request_missing(self):
        uk = Language.load("uk")
        made = [(c, t) for c, t in conversation.records(names.marked(uk)) if c.switch and c.asked >= 0][:5]
        cut = [(c, t.replace("\n".join(conversation.asking(names.marked(uk), c)) + "\n", "", 1))
               for c, t in made]
        with mock.patch.object(conversation, "records", lambda lang: cut):
            found = validate.conversing(uk)
        self.assertEqual(len([f for f in found if "no request to switch" in f]), len(made))


if __name__ == "__main__":
    unittest.main()
