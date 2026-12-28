"""python -m unittest nsm.test_translate

A record with two languages (core/translate.py) is in the file of the
language its request is in, goes both ways between that language and
each other, and holds the two tellings of one scene: each part is in
the script of its own language, a question after the text is in the
record's own, and the validator finds a record whose request names
another language or whose translation is another scene's. A story or a
talk asked in two languages has its text in one script, its questions
in one, and each answer in the script of its question, or of the
language the first question asks it in; one in ten is. A chat that
switches language asks in this one up to the switch and in the other
after it, the reply in the language asked, one in ten; the validator
finds a request to switch that is missing.
"""

from __future__ import annotations

import re
import unittest
from collections import Counter
from functools import cache
from unittest import mock

from nsm import shared, validate
from nsm.__main__ import build, one_pass
from nsm.core import conversation, names, talk, translate
from nsm.core.realize import Language
from nsm.core.story import Library, generate, seeded

LANGS = tuple(Language.available())
LATIN = re.compile(r"[A-Za-z]")
CYRILLIC = re.compile(r"[Ѐ-ӿ]")
QUOTED = re.compile(r"[«„“]\s*([^»”“]*?[?!.]?)\s*[»”“]")

# all the records of a type are built once for the tests that read them (nsm/shared.py)
setUpModule, tearDownModule = shared.start, shared.stop


@cache
def records(code: str) -> list:
    return translate.records(names.marked(Language.load(code)))


def foreign(code: str, text: str) -> bool:
    """Whether `text` has letters of a script `code` does not write in."""
    return bool((LATIN if code == "uk" else CYRILLIC).search(text))


def parts(code: str, t, text: str) -> list[tuple[str, str]]:
    """(language, text) for each part of a record."""
    lines = text.split("\n")
    if t.shape in translate.WORDED:
        quoted = QUOTED.search(lines[0][2:]).group(1)
        answer = code if t.shape in ("means", "which") else t.target
        return [(code, lines[0][2:].replace(quoted, "")), (t.source, quoted), (answer, lines[1][2:])]
    if t.shape == "say":
        quoted = QUOTED.search(lines[0][2:]).group(1)
        return [(code, lines[0][2:].replace(quoted, "")), (t.source, quoted), (t.target, lines[1][2:])]
    request, src = (lines[0], lines[1]) if t.shape == "ask" else (lines[1], lines[0])
    return ([(code, request[2:]), (t.source, src), (t.target, lines[2][2:])]
            + [(code, line[2:]) for line in lines[3:]])


class Records(unittest.TestCase):
    def test_sample_is_the_start_of_the_release(self):
        for code in LANGS:
            lang = names.marked(Language.load(code))
            self.assertEqual(one_pass("translate", lang, 40), records(code)[:40], code)

    def test_both_ways_with_every_other_language(self):
        for code in LANGS:
            ways = Counter((t.source, t.target) for t, _ in records(code) if t.shape in translate.SHAPES)
            others = [c for c in LANGS if c != code]
            self.assertEqual(set(ways), {(code, o) for o in others} | {(o, code) for o in others}, code)
            self.assertLess(max(ways.values()), 1.2 * min(ways.values()), code)
            shapes = Counter(t.shape for t, _ in records(code))
            self.assertEqual(set(shapes), set(translate.SHAPES) | set(translate.WORDED), code)

    def test_each_part_in_its_own_script(self):
        for code in LANGS:
            for t, text in records(code):
                for lang, part in parts(code, t, text):
                    self.assertFalse(foreign(lang, part), (code, lang, part))

    def test_fits_the_context(self):
        for code in LANGS:
            self.assertLessEqual(max(len(text) for _, text in records(code)), translate.LONGEST)
            self.assertGreater(len(records(code)), 0.95 * translate.RECORDS)

    def test_no_money_in_two_languages(self):
        """Each language names its own money (`translate.OWN`): no scene of
        a translation names it, nor does a word asked of."""
        for code in ("uk", "en"):
            for t, text in records(code):
                if t.shape in translate.SHAPES or t.shape == "which":
                    self.assertFalse(translate.owned(translate.scene(t)), (code, text))
                else:
                    self.assertNotIn(t.seed, translate.OWN, (code, text))

    def test_some_texts_are_asked_of_after(self):
        for code in LANGS:
            texts = [text for t, text in records(code) if t.shape in ("ask", "after")]
            after = [text for text in texts if len(text.split("\n")) > 3]
            self.assertGreater(len(after), 0.35 * len(texts), code)
            self.assertLess(len(after), 0.65 * len(texts), code)


class Check(unittest.TestCase):
    def test_reads_every_record_back(self):
        self.assertEqual(validate.translations(Language.load("pl")), [])

    def test_finds_another_language_named(self):
        uk = Language.load("uk")
        named = uk.translate["languages"]
        first = records("uk")[:40]
        swapped = []
        for t, text in first:
            wrong = next(c for c in named if c not in (t.source, t.target))
            swapped.append((t, text.replace(named[t.target]["in"], named[wrong]["in"], 1)))
        with mock.patch.object(translate, "records", lambda lang: swapped):
            found = validate.translations(uk)
        self.assertEqual(len([f for f in found if "the request names" in f]), len(first))

    def test_finds_another_word(self):
        en = Language.load("en")
        words = [(t, text) for t, text in records("en") if t.shape in ("word", "means")][:30]
        moved = [(t, text.split("\n")[0] + "\n" + words[(i + 1) % 30][1].split("\n")[1])
                 for i, (t, text) in enumerate(words)]
        with mock.patch.object(translate, "records", lambda lang: moved):
            found = validate.translations(en)
        self.assertEqual(len(found), len([1 for i, (t, _) in enumerate(words)
                                          if words[(i + 1) % 30][0].seed != t.seed
                                          or words[(i + 1) % 30][0].shape != t.shape]))

    def test_finds_another_scene(self):
        uk = Language.load("uk")
        texts = [(t, text) for t, text in records("uk") if t.shape == "ask"][:6]
        moved = [(t, "\n".join([text.split("\n")[0], texts[(i + 1) % 6][1].split("\n")[1],
                                *text.split("\n")[2:]])) for i, (t, text) in enumerate(texts)]
        with mock.patch.object(translate, "records", lambda lang: moved):
            found = validate.translations(uk)
        self.assertEqual(len(found), 6)


def script(text: str) -> str:
    """"uk" for Cyrillic letters, "en" for Latin ones, "" for none or both."""
    latin, cyrillic = bool(LATIN.search(text)), bool(CYRILLIC.search(text))
    return "" if latin == cyrillic else "en" if latin else "uk"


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
