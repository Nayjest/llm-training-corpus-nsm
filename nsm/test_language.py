"""python -m unittest nsm.test_language

A chat answers in the language of the user's last message, every time:
no record of a chat kind says a word in another script — Latin in
Ukrainian, Cyrillic in English, Spanish or Polish — but a chat that goes
on in another language (`nsm.test_conversation` reads those). A word that
is a name of code («Python», «ASCII») is no chat kind's. Some user lines are
typed as people type them: lower case, with no final mark.

One story or talk in ten uses two languages. Each answer uses the
language of its question or the language the first question asks for.
"""

from __future__ import annotations

import random
import re
import unittest

from nsm import shared
from nsm.__main__ import build
from nsm.core import about, arithmetic, chatfacts, conversation, known, names, talk, translate
from nsm.core.realize import Language
from nsm.core.story import Library, generate, seeded

LATIN = re.compile(r"[A-Za-z]")
CYRILLIC = re.compile(r"[Ѐ-ӿ]")
CHATS = ("unknown", "followup", "form", "hello")

setUpModule, tearDownModule = shared.start, shared.stop


def script(text: str) -> str:
    """"uk" for Cyrillic letters, "en" for Latin ones, "" for none or both."""
    latin, cyrillic = bool(LATIN.search(text)), bool(CYRILLIC.search(text))
    return "" if latin == cyrillic else "en" if latin else "uk"


def texts(code: str) -> list[str]:
    lang, library = Language.load(code), Library.load()
    return ([t for kind in CHATS for _, t in chatfacts.records(lang, kind)]
            + [t for _, t in known.records(lang)]
            + [t for c, t in conversation.records(lang) if not c.switch]
            + [t for _, t in about.records(lang)]
            + [t for _, t in arithmetic.records(lang, library, random.Random(0))])


class OneLanguage(unittest.TestCase):
    def test_no_other_script(self) -> None:
        for code in tuple(Language.available()):
            other = LATIN if code == "uk" else CYRILLIC
            stray = [t for t in texts(code) if other.search(t)]
            self.assertEqual(stray[:3], [], code)

    def test_some_lines_typed(self) -> None:
        for code in ("uk", "en"):
            asked = [line[2:] for t in texts(code) for line in t.split("\n") if line.startswith("> ")]
            typed = [a for a in asked if a[:1].isalpha() and a == a.lower() and not a.endswith(("?", "."))]
            self.assertGreater(len(typed), 0.05 * len(asked), code)


class Crossed(unittest.TestCase):
    def check(self, text: str) -> None:
        lines = text.split("\n")
        told = [line for line in lines if not line.startswith(("> ", "< "))]
        asked = [line[2:] for line in lines if line.startswith("> ")]
        said = [line[2:] for line in lines if line.startswith("< ")]
        self.assertEqual({script(line) for line in told} - {""}, {script(" ".join(told))}, text)
        self.assertEqual({script(q) for q in asked}, {"uk"} if "англійською" in asked[0]
                         else {script(asked[0])}, text)
        answers = {script(a) for a in said} - {""}
        if "англійською" in asked[0]:
            self.assertEqual(answers, {"en"}, text)
            self.assertEqual(script(" ".join(told)), "uk", text)
        else:
            self.assertLessEqual(answers, {script(asked[0])}, text)
            self.assertNotEqual(script(" ".join(told)), script(asked[0]), text)

    def test_a_story_in_two_languages(self):
        library = Library.load()
        uk = names.marked(Language.load("uk"))
        told = [k for k, s in sorted(library.scenarios.items())
                if all(Language.load(c).supports(s, library.actions) for c in ("uk", "en"))]
        for i, kind in enumerate(told[:60]):
            scene = generate(library, seeded("crossed", i), kind)
            text = translate.crossed(uk, f"crossed/{i}", lambda l, rng, key: l.render(scene, rng=rng, parallel=key),
                                     lambda code: code == "en", always=True)
            self.check(text)

    def test_a_talk_in_two_languages(self):
        library = Library.load()
        uk = names.marked(Language.load("uk"))
        for i in range(40):
            said = talk.draw(library, seeded("talk", i))
            text = translate.crossed(uk, f"talk/{i}", lambda l, rng, key: talk.render(l, said, rng),
                                     lambda code: code == "en", always=True)
            if text is not None:
                self.check(text)

    def test_one_in_ten(self):
        items = build(["stories", "talk"], "uk", 600, 99, 3)
        two = [i for i in items if LATIN.search(i.text)]
        self.assertGreater(len(two), 0.06 * len(items))
        self.assertLess(len(two), 0.14 * len(items))


if __name__ == "__main__":
    unittest.main()
