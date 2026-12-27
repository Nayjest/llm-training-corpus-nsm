"""python -m unittest nsm.test_language

A chat answers in the language of the user's last message, every time:
no record of a chat kind says a word in another script — Latin in
Ukrainian, Cyrillic in English, Spanish or Polish — but a chat that goes
on in another language (`nsm.test_translate` reads those). A word that is a name
of code («Python», «ASCII») is no chat kind's. And some user lines are
typed as people type them: lower case, with no final mark.
"""

from __future__ import annotations

import random
import re
import unittest

from nsm.core import about, arithmetic, chatfacts, conversation, known
from nsm.core.realize import Language
from nsm.core.story import Library

LATIN = re.compile(r"[A-Za-z]")
CYRILLIC = re.compile(r"[Ѐ-ӿ]")
CHATS = ("unknown", "followup", "form", "hello")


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


if __name__ == "__main__":
    unittest.main()
