"""python -m unittest nsm.test_spelling

Spelling records (core/spelling.py): a name or a word as it is written.
The test reads the records as code points: a spelling joins back into
its word, the letter at a place is the one there, a word in ASCII has no
code point past 127, and a word without its marks has none of the
language's marked letters. No word of any record mixes two alphabets: a
name is never written with a look-alike letter of another. A held-out
name's record shows it, so it goes to `probe`; a name added to a list
changes a record or two of each operation, not the records after it.
The validator works every answer out again from the question alone, and
a wrong one of any operation fails.
"""

from __future__ import annotations

import functools
import re
import unittest
import unicodedata
from collections import Counter
from dataclasses import replace
from unittest import mock

from nsm import release, validate
from nsm.core import names, spelling
from nsm.core.realize import Language
from nsm.core.spelling import Record

LANGS = tuple(Language.available())
load = functools.cache(Language.load)


@functools.cache
def records(code: str) -> list[tuple[Record, str]]:
    return spelling.records(load(code))


class Records(unittest.TestCase):
    def test_every_operation_asked(self):
        marked = {"es", "pl", "fr", "de"}     # the languages whose section has `plain` and `ascii`
        for code in LANGS:
            asked = Counter(r.op for r, _ in records(code))
            ops = set(spelling.OPERATIONS) - ({"marked", "strip", "ascii"} if code not in marked
                                              else set())
            self.assertEqual(set(asked), ops, code)
            self.assertEqual(len({t for _, t in records(code)}), len(records(code)), code)

    def test_records(self):
        uk, en, pl, es = "uk", "en", "pl", "es"
        said = {
            (uk, Record("spell", "Ткаченко", "surname")):
                "> Продиктуй по літерах прізвище «Ткаченко».\n< Т-к-а-ч-е-н-к-о.",
            (uk, Record("join", "Ярослав", "first")):
                "> Яке ім'я пишеться так: Я-р-о-с-л-а-в?\n< Ярослав.",
            (uk, Record("nth", "Ткаченко", "surname", n=5)):
                "> Назви п'яту літеру прізвища «Ткаченко».\n< П'ята літера — «е».",
            (uk, Record("count", "Ткаченко", "surname", letter="к")):
                "> Скільки літер «к» в прізвищі «Ткаченко»?\n< Дві.",
            (uk, Record("capital", "ярослав", "first")):
                "> Напиши ім'я «ярослав» з великої літери.\n< Ярослав.",
            (uk, Record("twin", letter="р")):
                "> Яка латинська літера схожа на українську «р»?\n< Латинська «p».",
            (en, Record("twin", letter="p", own=True)):
                "> Which Cyrillic letter looks like the Latin “p”?\n< The Cyrillic “р”.",
            (en, Record("count", "Jessica", "first", letter="s")):
                "> How many times does “s” appear in the name “Jessica”?\n< Twice.",
            (es, Record("ascii", "Lladó", "surname")):
                "> ¿Tiene el apellido «Lladó» solo caracteres ASCII?\n< No: la quinta letra, la «ó», no es ASCII.",
            (pl, Record("ascii", "Kowalski", "surname")):
                "> Czy nazwisko „Kowalski” ma tylko znaki ASCII?\n< Tak.",
            (pl, Record("marked", "Wójcik", "surname")):
                "> Jakie polskie znaki są w nazwisku „Wójcik”?\n< „ó”.",
            (pl, Record("strip", "Łódź", "word")):
                "> Jak napisać słowo „Łódź” bez polskich znaków?\n< Lodz.",
            (es, Record("strip", "Fernández", "surname")):
                "> ¿Cómo se escribe el apellido «Fernández» sin tilde?\n< Fernandez.",
        }
        for (code, r), text in said.items():
            self.assertEqual(spelling.render(load(code), r), text)

    def test_answers_by_other_means(self):
        for code in LANGS:
            lang = load(code)
            plain = lang.spelling.get("plain", {})
            for r, text in records(code):
                answer = text.split("\n")[1][2:-1]
                with self.subTest(code=code, text=text):
                    if r.op == "spell":
                        self.assertEqual(answer.replace("-", ""), r.word)
                    elif r.op in ("upper", "lower", "capital"):
                        self.assertEqual(answer.lower(), r.word.lower())
                        self.assertNotEqual(answer, r.word)
                    elif r.op == "strip":
                        self.assertFalse({c.lower() for c in answer} & set(plain))
                        # a mark may come off as two letters: «ö» → «oe»
                        self.assertEqual(len(answer), sum(len(plain.get(c.lower(), c)) for c in r.word))
                    elif r.op == "ascii":
                        self.assertEqual(r.word.isascii(), answer == lang.answers["yes"][:-1])

    def test_twins_are_two_letters(self):
        for code in LANGS:
            for a, b in spelling.twins(load(code)).items():
                self.assertNotEqual(a, b)
                self.assertNotEqual(a.isascii(), b.isascii(), (code, a, b))

    def test_no_word_mixes_alphabets(self):
        """Every word of every record is written in one alphabet: no name
        with a Latin letter that looks Ukrainian, or the other way."""
        def script(c: str) -> str:
            return unicodedata.name(c, "").split(" ")[0]
        for code in LANGS:
            for _, text in records(code):
                for word in re.findall(r"[^\W\d_]+", text):
                    self.assertEqual(len({script(c) for c in word}), 1, (code, word, text))

    def test_held_names_shown(self):
        """A held-out name is asked about, and the text shows it, so the
        release puts its record in `probe`."""
        for code in LANGS:
            lang = load(code)
            held = release.Held.of(lang)
            forms = names.held_forms(lang)
            asked = [(r, t) for r, t in records(code) if r.what != "word"
                     and (r.word in forms or r.word.capitalize() in forms)]
            self.assertTrue(asked, code)
            for r, text in asked:
                self.assertTrue(held.named(text), text)

    def test_a_name_more_changes_little(self):
        lang = load("uk")
        more = {**lang.first_names, "m": [*lang.first_names["m"], {"name": "Остромир", "gender": "m"}]}
        before = {t for _, t in records("uk")}
        after = {t for _, t in spelling.records(replace(lang, first_names=more, _memo={}))}
        self.assertLessEqual(len(before ^ after), 2 * len(spelling.NAMES))


class Checker(unittest.TestCase):
    """Each operation's answer made wrong is found by the validator."""

    WRONG = {
        "spell": lambda a: a[:-3] + a[-1:] if len(a) > 4 else a + "-а",
        "join": lambda a: a[:-1],
        "first": lambda a: a.replace("«", "«ж", 1),
        "nth": lambda a: a.replace("«", "«щ", 1),
        "length": lambda a: "Сорок",
        "count": lambda a: "Сорок",
        "upper": lambda a: a.lower(),
        "capital": lambda a: a.lower(),
        # the letter that looks like it, the Ukrainian one, not the Latin twin
        "twin": lambda a: a.translate({ord(v): k for k, v in spelling.twins(load("uk")).items()}),
    }

    def test_wrong_answers_caught(self):
        lang = load("uk")
        real = spelling.render
        firsts = {}
        for r, text in records("uk"):
            firsts.setdefault(r.op, (r, text))
        for op, wrong in self.WRONG.items():
            r, text = firsts[op]
            asked, said = text.split("\n")
            bad = f"{asked}\n< {wrong(said[2:-1])}."
            with self.subTest(op=op), mock.patch.object(
                    spelling, "asked", lambda lang, r=r: [r]), mock.patch.object(
                    spelling, "render", lambda lang, rr, bad=bad: bad):
                self.assertEqual(validate.spellings(lang), [f"spelling: «{bad}»"])
        with mock.patch.object(spelling, "render", real):
            self.assertEqual(validate.spellings(lang), [])

    def test_marks_and_ascii_caught(self):
        lang = load("pl")
        for r, wrong in ((Record("marked", "Wójcik", "surname"), "„o”"),
                         (Record("marked", "Kowalski", "surname"), "„a”"),
                         (Record("strip", "Łódź", "word"), "Lódz"),
                         (Record("ascii", "Kaproń", "surname"), "Tak"),
                         (Record("ascii", "Kaproń", "surname"), "Nie: piąta litera, „o”, nie należy do ASCII"),
                         (Record("ascii", "Kowalski", "surname"), "Nie")):
            asked = spelling.render(lang, r).split("\n")[0]
            bad = f"{asked}\n< {wrong}."
            with self.subTest(r=r), mock.patch.object(
                    spelling, "asked", lambda lang, r=r: [r]), mock.patch.object(
                    spelling, "render", lambda lang, rr, bad=bad: bad):
                self.assertEqual(validate.spellings(lang), [f"spelling: «{bad}»"])


if __name__ == "__main__":
    unittest.main()
