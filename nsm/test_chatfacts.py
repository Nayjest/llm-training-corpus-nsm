"""python -m unittest nsm.test_chatfacts

The chat kinds: what each record asks is answered from its facts, in
the form it asks for. The full read-back is `nsm.validate`'s
(`chatted`); here the draw and the answers are checked directly.
"""

from __future__ import annotations

import unittest
from collections import Counter
from dataclasses import replace

from nsm.core import chatfacts, logic
from nsm.core.realize import Language


def unknown_answers(lang: Language, r: chatfacts.ChatRecord) -> set[str]:
    """Every answer an `unknown` record may get: the grammar's wordings
    for its system line, each with what is not known said again."""
    return {chatfacts.unknown_answer(lang, replace(r, answer=a))
            for a in range(len(chatfacts.answers_of(lang, r)))}


class ChatFacts(unittest.TestCase):
    def test_each_kind_draws_its_records(self) -> None:
        for kind in chatfacts.KINDS:
            made = chatfacts.made(kind)
            shapes = {"followup": len(chatfacts.SHAPES), "unknown": 2}.get(kind, 1)
            self.assertEqual(len(made), chatfacts.HELLO_RECORDS if kind == "hello"
                             else chatfacts.RECORDS * shapes)
            self.assertEqual({r.kind for r in made}, {kind})
            with_system = sum(r.system[1] >= 0 for r in made)
            if kind in ("form", "hello"):     # an instruction, or the opening, comes first
                self.assertEqual(with_system, 0)
            else:
                self.assertTrue(0.3 * len(made) < with_system < 0.7 * len(made), (kind, with_system))

    def test_answers_come_from_the_facts(self) -> None:
        for code in tuple(Language.available()):
            lang = Language.load(code)
            for kind in chatfacts.KINDS:
                for r in chatfacts.made(kind):
                    lines = chatfacts.render(lang, r).split("\n")
                    answers = [l[2:] for l in lines if l.startswith("< ")]
                    if kind == "hello":
                        g = lang.hello
                        opened = r.greeting >= 0 or bool(r.opener)
                        greeting = [chatfacts.variant(g["greetings"], r.greeting)] if r.greeting >= 0 else []
                        if opened:
                            self.assertTrue(answers[0].startswith(" ".join(greeting)))
                        self.assertEqual(len(answers), opened + bool(r.facts) + bool(r.closer))
                        if r.closer == "bye":           # a goodbye gets the same words back
                            self.assertEqual(lines[-1][2:], lines[-2][2:])
                        elif r.closer:
                            self.assertIn(answers[-1], g[chatfacts.CLOSINGS[r.closer]])
                    elif kind == "unknown":
                        self.assertEqual(len(answers), 1)
                        self.assertIn(answers[0], unknown_answers(lang, r))
                    elif kind == "followup" and r.shape == "back":
                        # who, then the other one by name, then the first by their pronoun
                        self.assertEqual(answers[0], chatfacts.who_said(lang, r, r.people[r.asked])[1])
                        self.assertEqual(answers[1], chatfacts.yes_no(lang, chatfacts.said_of(r, r.other, r.between)))
                        self.assertEqual(answers[2], chatfacts.yes_no(lang, chatfacts.fact_of(r, r.asked, r.pred2).yes))
                        self.assertNotEqual(chatfacts.gender(r.people[r.asked]), chatfacts.gender(r.people[r.other]))
                    elif kind == "followup" and r.shape:
                        self.assertEqual(answers[0], chatfacts.yes_no(lang, chatfacts.said_of(r, r.asked, r.pred)))
                        if r.shape in ("and", "correct"):
                            self.assertEqual(answers[1], chatfacts.yes_no(lang, chatfacts.said_of(r, r.other, r.pred)))
                        else:
                            more = chatfacts.also(r)
                            self.assertEqual(answers[1], chatfacts.name_of(lang, r.people[more[0]]) + "."
                                             if more else lang.followup["nobody_else"])
                            self.assertEqual(answers[2:], [lang.followup["nobody_else"]] if r.again else [])
                    elif kind == "followup":
                        self.assertEqual(answers[0], chatfacts.who_said(lang, r, r.people[r.asked])[1])
                        self.assertEqual(answers[1], chatfacts.yes_no(lang, chatfacts.fact_of(r, r.asked, r.pred2).yes))
                    elif r.form == "one_word":
                        self.assertEqual(len(answers[0].split()), 1, answers)
                    elif r.form == "full_sentence":
                        # the fact, in the words the question asks it in
                        record = logic.Record(r.kind, False, r.people, (), r.facts)
                        self.assertEqual(answers[0], lang.fill(logic.fact(
                            lang, record, replace(chatfacts.fact_of(r, r.asked, r.pred), form=r.asks))))
                    else:
                        self.assertIn(answers[0], (lang.answers["yes"], lang.answers["no"]))

    def test_the_follow_ups_are_drawn_evenly(self) -> None:
        made = chatfacts.made("followup")
        self.assertEqual(Counter(r.shape for r in made), {s: chatfacts.RECORDS for s in chatfacts.SHAPES})
        # «А Мар'ям?»: yes, no and not said, about a third each
        others = Counter(chatfacts.said_of(r, r.other, r.pred) for r in made if r.shape in ("and", "correct"))
        third = 2 * chatfacts.RECORDS / 3
        self.assertTrue(all(0.75 * third < n < 1.25 * third for n in others.values()) and len(others) == 3, others)
        # «А хто ще?»: a name or nobody, about half each; «А ще?» only after a name
        named = [bool(chatfacts.also(r)) for r in made if r.shape == "else"]
        self.assertTrue(0.375 * chatfacts.RECORDS < sum(named) < 0.625 * chatfacts.RECORDS, sum(named))
        self.assertFalse(any(r.again and not chatfacts.also(r) for r in made if r.shape == "else"))

    def test_hello_greets_back_and_says_what_it_does_when_asked(self) -> None:
        made = chatfacts.made("hello")
        # an opening alone, a closer alone, or a short chat: about a third each
        self.assertTrue(0.2 * len(made) < sum(bool(r.facts) for r in made) < 0.45 * len(made))
        self.assertTrue(0.2 * len(made) < sum(not r.opener and r.greeting < 0 for r in made) < 0.45 * len(made))
        self.assertEqual(set(r.opener for r in made if r.greeting >= 0), set(chatfacts.OPENERS))
        self.assertEqual(set(r.closer for r in made), {"", *chatfacts.CLOSERS})
        lang = Language.load("uk")
        for r in made:
            if r.greeting < 0 and not r.opener:
                continue
            reply = chatfacts.render(lang, r).split("\n")[1]
            # «Як справи?» — «Усе гаразд, дякую.»; what it does only on
            # «Хто ти?» or «Що ти вмієш?»
            self.assertEqual(r.opener == "how", any(f in reply for f in lang.hello["fine"]))
            self.assertEqual(r.opener in ("who", "what", "name", "human"),
                             any(d in reply for d in lang.hello["does"]))
            self.assertEqual(r.opener == "name", any(n in reply for n in lang.hello["no_name"]))
            self.assertEqual(r.opener == "human", any(n in reply for n in lang.hello["not_human"]))
            # «Якими мовами ти говориш?» — every language of the corpus
            self.assertEqual(r.opener == "languages",
                             all(t in reply for t in lang.hello["tongues"].values()))
            if r.opener == "likes":           # «Ти любиш тепло?» — no likes, «А ти?»
                self.assertTrue(any(n in reply for n in lang.hello["no_likes"]), reply)
            else:
                self.assertTrue(reply.endswith(tuple(lang.hello["asks"])), reply)
            self.assertEqual(r.greeting >= 0, reply[2:].startswith(tuple(lang.hello["greetings"])))

    def test_unknown_with_no_text(self) -> None:
        made = chatfacts.made("unknown")
        bare = [r for r in made if not r.facts]
        self.assertEqual(len(bare), chatfacts.RECORDS)
        self.assertEqual(set(Counter(r.asking for r in bare)), set(chatfacts.ASKING))
        lang = Language.load("uk")
        for r in bare:
            lines = chatfacts.render(lang, r).split("\n")
            asked = [l for l in lines if not l.startswith(("> ", "< "))]
            self.assertLessEqual(len(asked), 1)          # a system line at most, no text
            self.assertIn(lines[-1][2:], unknown_answers(lang, r))

    def test_unknown_answers_as_the_system_line_asks(self) -> None:
        """«Відповідай коротко.» gets «Невідомо.»; «…відповідай, що
        невідомо» an answer with «невідомо»; «…скажи, що не знаєш» one
        that says so; and what is not known is said again as a clause
        where the wording has one: «Невідомо, де живе Іван.»"""
        lang = Language.load("uk")
        for r in chatfacts.made("unknown"):
            said = chatfacts.render(lang, r).split("\n")[-1][2:]
            if r.system[0] == "brief":
                self.assertEqual(said, lang.answers["unknown"])
            elif r.system == ("unknown", 1):
                self.assertTrue(said.startswith("Невідомо"), said)
            elif r.system == ("unknown", 0):
                self.assertTrue(said.startswith(("Не знаю", "Я не знаю")), said)
            if r.asking == "where" and "," in said:
                self.assertIn(chatfacts.name_of(lang, chatfacts._unknown_of(r)), said)

    def test_a_fact_said_again_of_another_says_too(self) -> None:
        lang = Language.load("uk")
        r = chatfacts.ChatRecord("followup", (0, 1), (logic.Fact(0, "dog", True), logic.Fact(1, "dog", True)))
        first, second = (chatfacts.name_of(lang, i) for i in (0, 1))
        self.assertEqual(chatfacts.facts_line(lang, r), f"{first} має собаку. {second} теж має собаку.")

    def test_the_forms_are_drawn_evenly(self) -> None:
        forms = Counter(r.form for r in chatfacts.made("form"))
        self.assertEqual(set(forms), set(chatfacts.FORMS))
        self.assertTrue(all(n > 50 for n in forms.values()))


class Thread(unittest.TestCase):
    def test_finds_a_correction_or_a_pronoun_back_answered_otherwise(self) -> None:
        from unittest import mock
        from nsm import validate
        from nsm.core import followup
        lang = Language.load("uk")
        made = [(r, t) for r, t in validate.records_of(followup, lang) if r.shape in ("correct", "back")][::40]
        flipped = []
        for r, t in made:
            lines = t.split("\n")
            lines[-1] = "< Ні." if lines[-1] != "< Ні." else "< Так."
            flipped.append((r, "\n".join(lines)))
        with mock.patch.object(validate, "records_of", lambda module, lang, *more: flipped):
            found = validate.chatted(lang, "followup")
        self.assertEqual(len(found), len(made))


class Phrasing(unittest.TestCase):
    """Facts said as a chat says them, and questions in several wordings."""

    def test_two_people_share_a_sentence(self) -> None:
        lang = Language.load("uk")
        texts = [t for r, t in chatfacts.records(lang, "followup")]
        self.assertTrue(any(", а " in t.split("\n")[0] and t.split("\n")[0].endswith(" ні.") for t in texts))
        self.assertTrue(any(t.startswith("Ні ") for t in texts))

    def test_who_in_every_wording_and_its_answer(self) -> None:
        lang = Language.load("uk")
        asked = Counter()
        for kind in ("followup", "hello"):
            for r, t in chatfacts.records(lang, kind):
                for k, (q, _) in enumerate(chatfacts.who_wordings(lang, r.pred) if r.pred else []):
                    if f"> {lang.fill(q)}\n" in t + "\n":
                        asked[r.pred, k] += 1
        self.assertTrue(asked["dog", 3] and asked["dog", 4], asked)       # «У кого є собака?», «Чий собака?»
        self.assertEqual({k for _, k in asked}, set(range(5)))

    def test_a_yes_no_with_no_chy(self) -> None:
        lang = Language.load("pl")
        # `back`'s last question has a pronoun, which takes «czy»
        texts = [t for r, t in chatfacts.records(lang, "followup") if r.plain and r.shape and r.shape != "back"]
        self.assertTrue(texts and all("\n> Czy " not in t for t in texts))

    def test_every_allowed_reply_is_in_the_table(self) -> None:
        lang = Language.load("uk")
        table = chatfacts.reply_table("uk")
        for r, text in chatfacts.records(lang, "hello"):
            lines = text.split("\n")
            for said, reply in zip(lines, lines[1:]):
                if said.startswith("> ") and reply.startswith("< ") and said[2:] in table:
                    self.assertIn(reply[2:], table[said[2:]])
        self.assertEqual(len(table["Як справи?"]), len(lang.hello["fine"]) * len(lang.hello["asks"]))


if __name__ == "__main__":
    unittest.main()
