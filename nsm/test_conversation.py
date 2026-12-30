"""python -m unittest nsm.test_conversation

Conversations switch topic: two to four records of other types, two in
a row never of one type, at most one a text; most open with a greeting
and many close with thanks or goodbye. Lever L4: some go back to their
text at the end, two topics on, and some ask which capital came first or
last; the validator finds either answered from the wrong turn. The full split is `nsm.validate`'s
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
            self.assertIn(len(kinds), (2, 3, 4))
            self.assertTrue(all(a != b for a, b in zip(kinds, kinds[1:])), kinds)
            self.assertLessEqual(sum(k in conversation.TEXTS for k in kinds), 1)
        self.assertEqual({k for c in self.made for k, _ in c.topics}, set(conversation.TOPICS))

    def test_longer_chats_keep_a_thread(self) -> None:
        n = len(self.made)
        self.assertTrue(0.05 * n < sum(len(c.topics) == 4 for c in self.made) < 0.3 * n)
        backs = [c for c in self.made if c.back >= 0]
        self.assertTrue(backs)
        for c in backs:
            kinds = [k for k, _ in c.topics]
            text = next(i for i, k in enumerate(kinds) if k in ("followup", "unknown", "story"))
            self.assertGreaterEqual(len(kinds) - text - 1, 2, kinds)
            self.assertEqual(c.switch, 0)
        self.assertTrue(any(c.capital for c in self.made))

    def test_the_end_goes_back_to_the_text(self) -> None:
        lang = names.marked(Language.load("uk"))
        raw = Language.load("uk")
        for c in [c for c in self.made if c.back >= 0 and "story" not in dict(c.topics)][:20]:
            _, text = conversation._record(lang, c, None)
            r = next(r for kind, r, _ in conversation.parts(lang, c) if kind in ("followup", "unknown"))
            fact = r.facts[c.back % len(r.facts)]
            lines = names.plain(raw, text).split("\n")
            at = lines.index(names.plain(raw, conversation.back_lines(lang, r, c.back)[0]))
            self.assertTrue(lines[at].startswith("> А "), lines[at])
            self.assertEqual(lines[at + 1], "< " + ("Так." if fact.yes else "Ні."))

    def test_a_story_is_asked_again_at_the_end(self) -> None:
        lang = names.marked(Language.load("en"))
        raw = Language.load("en")
        backs = [c for c in self.made if c.back >= 0 and "story" in dict(c.topics)]
        self.assertGreater(len(backs), 20)
        for c in backs[:20]:
            _, text = conversation._record(lang, c, None)
            story = next(r for kind, r, _ in conversation.parts(lang, c) if kind == "story")
            shown, (asked, answer) = conversation.story_back(lang, story, c.back)
            lines = names.plain(raw, text).split("\n")
            at = lines.index(names.plain(raw, asked))
            # asked at the end, with the answer the story gives, and not with the story
            self.assertTrue(lines[at].startswith("> And "), lines[at])
            self.assertEqual(lines[at + 1], names.plain(raw, answer))
            self.assertEqual(lines.count(names.plain(raw, asked)), 1)
            self.assertIn(names.plain(raw, "\n".join(shown)), "\n".join(lines))

    def test_which_capital_came_first(self) -> None:
        lang = Language.load("en")
        for c in [c for c in self.made if c.capital][:20]:
            said = [(kind, r) for kind, r, _ in conversation.parts(lang, c)]
            capitals = conversation.capitals_of(said)
            self.assertGreaterEqual(len(capitals), 2)
            asked, answer = conversation.capital_lines(lang, c.capital, c.capital_wording, capitals)
            city = capitals[0] if c.capital == "first" else capitals[-1]
            self.assertEqual(answer, f"< {lang.geography['cities'][city]['nom']}.")

    def test_finds_the_thread_answered_from_the_wrong_turn(self) -> None:
        lang = Language.load("uk")
        made = [(c, text) for c, text in validate.records_of(conversation, lang) if c.back >= 0 or c.capital][:12]
        wrong = []
        for c, text in made:
            lines = text.split("\n")
            k = next(i for i in range(len(lines) - 1, 0, -1) if lines[i - 1].startswith(("> А ", "> Яку", "> Яке",
                                                                                         "> Нагадай")))
            lines[k] = "< Не знаю."
            wrong.append((c, "\n".join(lines)))
        with mock.patch.object(validate, "records_of", lambda module, lang, *more: wrong):
            found = validate.conversing(lang)
        # each changed chat found, once or more (a question about the chat after it reads the turn too)
        self.assertEqual(len({f[f.index("«"):] for f in found}), len(made))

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
            for kind, r, part in conversation.parts(lang, c, drawn)[:c.switch or None]:
                if kind == "story" and c.back >= 0:     # one question kept for the end
                    part = "\n".join(conversation.story_back(lang, r, c.back)[0])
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


class Held(unittest.TestCase):
    def test_a_held_scene_told_in_a_chat_is_held(self) -> None:
        # a chat's story carries its scenario and traits, as a story record
        # does, so the release keeps the false belief about a key out of train
        from nsm import release
        from nsm.__main__ import build
        lang = Language.load("en")
        held = release.Held.of(lang)
        told = [i for i in build(["conversation"], "en", 0, 99, 0) if "scene:false_belief" in i.tags]
        self.assertTrue(told)
        self.assertTrue(any(held.shows(i) for i in told))


if __name__ == "__main__":
    unittest.main()
