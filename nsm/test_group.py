"""python -m unittest nsm.test_group

Group talks (core/group.py): children choose a game. Where one says she
goes home, the talk ends before anyone goes: «why» asks why she said
so, and «did the children agree» is asked of all of them, so its «yes»
never counts her in.
"""

from __future__ import annotations

import functools
import random
import unittest

from nsm.core import group, talk
from nsm.core.realize import Language
from nsm.core.story import Ask

LANGS = tuple(Language.available())
load = functools.cache(Language.load)
SAYS = {"en": "would go home", "es": "dijo que se iría", "pl": "że pójdzie", "uk": "що піде",
        "de": "nach Hause gehen werde", "fr": "rentrait à la maison"}


def leaving(n: int = 300):
    """Group talks where someone says they go home, with their seeds."""
    for seed in range(n):
        t = group.draw(random.Random(seed))
        if t.pattern == "group:leave":
            yield seed, t


class Leave(unittest.TestCase):

    def test_agreed_is_asked_of_all_the_children(self):
        found = 0
        for _, t in leaving():
            for q in t.questions:
                if q.kind is Ask.YESNO:
                    found += 1
                    self.assertEqual(q.about.pred, "all_played")
                    self.assertFalse(q.yes)
        self.assertGreater(found, 0)

    def test_why_asks_why_she_said_it(self):
        for code in LANGS:
            lang = load(code)
            for seed, t in leaving(60):
                text = talk.render(lang, t, random.Random(seed))
                asked = [line for line in text.split("\n") if line.startswith("> ")]
                home = [line for line in asked if SAYS[code] in line]
                self.assertEqual(len(home), 1, (code, text))


if __name__ == "__main__":
    unittest.main()
