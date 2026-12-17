"""python -m unittest nsm.test_feelings

How one feels, answered with the word the text said it with: a story's
«Він засмутився» — «Сумує.»; a talk's «Погано!» — «Погано.». A scene's
feeling now and then told as a short text with its cause (`talk.cause`).
The full read-back is `nsm.validate`'s (`talks`).
"""

from __future__ import annotations

import random
import unittest

from nsm.core import names as roster
from nsm.core import talk
from nsm.core.realize import Language
from nsm.core.story import Ask, Library


class Feelings(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.library = Library.load()
        cls.talks = [talk.draw(cls.library, random.Random(i), kind="feeling") for i in range(200)]

    def answers(self, code: str, said: talk.Talk) -> list[str]:
        lang = Language.load(code)
        text = roster.plain(lang, talk.render(roster.marked(lang), said, random.Random(0)))
        return [line[2:] for line in text.split("\n") if line.startswith("< ")]

    def test_a_short_text_names_the_feeling(self) -> None:
        lang = Language.load("uk")
        named = {v for found in lang.answers["feelings"].values()
                 for v in ([found] if isinstance(found, str) else found.values())}
        short = [t for t in self.talks if t.layout == "cause"]
        self.assertTrue(0.1 * len(self.talks) < len(short) < 0.4 * len(self.talks), len(short))
        for said in short:
            self.assertEqual([q.kind for q in said.questions][:2], [Ask.FEEL, Ask.WHY])
            self.assertIn(self.answers("uk", said)[0], named)

    def test_a_talk_answers_with_its_own_words(self) -> None:
        lang = Language.load("uk")
        for said in [t for t in self.talks if t.layout != "cause"][:40]:
            at = [q.kind for q in said.questions].index(Ask.FEEL)
            self.assertIn(self.answers("uk", said)[at], (lang.answers["good"], lang.answers["bad"]))


if __name__ == "__main__":
    unittest.main()
