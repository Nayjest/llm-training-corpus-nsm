"""python -m unittest nsm.test_figure

Figure records (core/figure.py): a comparison, a metaphor, a
personification or an exaggeration said, then what it means in plain
words, why its image fits, yes or no, and its kind. The test reads the
texts as a reader would: the figure the questions quote is in the text,
the meaning never repeats the image, the yes-no asks the meaning or its
opposite and is answered so, and yes comes as often as no. The validator
reads each text back to the one figure that says it, so a text two
figures could say, a question about something else or a wrong answer
fails.
"""

from __future__ import annotations

import functools
import re
import unittest
from collections import Counter
from dataclasses import replace
from unittest import mock

from nsm import audit, validate
from nsm.core import figure
from nsm.core.figure import Record
from nsm.core.realize import Language

LANGS = ("en", "es", "pl", "uk")
load = functools.cache(Language.load)
MARTA, PETRO = 43, 6          # «Марта» and «Петро» in uk names.yaml


class Records(unittest.TestCase):
    def test_made_once_each_kind_balanced(self):
        made = figure.made()
        self.assertEqual(len(made), len(set(made)))
        self.assertEqual({r.kind for r in made}, set(figure.KINDS))
        asked = Counter((r.kind, r.yes) for r in made)
        for kind in figure.KINDS:
            self.assertEqual(asked[kind, True], asked[kind, False], kind)
        # two people of an exaggeration are a man and a woman: «він», «вона»
        for r in made:
            if r.kind == "exaggerate":
                self.assertNotEqual(figure.gender(r.a), figure.gender(r.b), r)

    def test_every_figure_in_every_language(self):
        for code in LANGS:
            lang = load(code)
            for r, text in figure.records(lang):
                with self.subTest(code=code, record=r):
                    self.assertNotIn("{", text)
                    story, *qa = text.split("\n")
                    self.assertEqual(len(qa), 2 * len(figure.QUESTIONS))
                    self.assertTrue(all(q.startswith("> ") for q in qa[::2]))
                    self.assertTrue(all(a.startswith("< ") for a in qa[1::2]))
                    # the questions quote what the text says
                    self.assertIn(figure.quote(lang, r).lower(), story.lower())
                    self.assertIn(figure.quote(lang, r).lower(), qa[0].lower())

    def test_meaning_is_plain(self):
        """What a figure means does not say its image again: «Дуже
        важка», not «як камінь»."""
        for code in LANGS:
            lang = load(code)
            images = {*(v["image"] for v in lang.figure["images"].values()),
                      *(v["doer"] for v in lang.figure["doers"].values()),
                      *(v["heap"] for v in lang.figure["heaps"].values())}
            for r in figure.made():
                meaning = figure.answer(lang, r, "meaning").lower()
                with self.subTest(code=code, record=r, meaning=meaning):
                    for image in images:
                        self.assertNotRegex(meaning, rf"(?<!\w){re.escape(image.lower())}(?!\w)")

    def test_yes_no_asks_meaning_or_opposite(self):
        for code in LANGS:
            lang = load(code)
            yes, no = lang.answers["yes"].rstrip("."), lang.answers["no"].rstrip(".")
            for r in figure.made():
                with self.subTest(code=code, record=r):
                    asked = figure.question(lang, r, "yesno", True)
                    other = figure.question(lang, r, "yesno", False)
                    self.assertNotEqual(asked, other)
                    self.assertEqual(figure.answer(lang, r, "yesno").rstrip("."),
                                     yes if r.yes else no)
                    self.assertEqual(figure.question(lang, r, "yesno"), asked if r.yes else other)

    def test_kind_answer(self):
        """A comparison says the word it is made with; the others name
        what they do. A metaphor of quantity («гора цукерок») names the
        exaggeration too."""
        starts = {"en": {"comparison": "A comparison", "metaphor": "A metaphor",
                         "person": "A personification", "exaggerate": "An exaggeration"},
                  "uk": {"comparison": "Порівняння", "metaphor": "Метафора",
                         "person": "Уособлення", "exaggerate": "Перебільшення"},
                  "pl": {"comparison": "Porównanie", "metaphor": "Metafora",
                         "person": "Personifikacja", "exaggerate": "Przesada"},
                  "es": {"comparison": "Una comparación", "metaphor": "Una metáfora",
                         "person": "Una personificación", "exaggerate": "Una exageración"}}
        for code in LANGS:
            lang = load(code)
            for r in figure.made():
                with self.subTest(code=code, record=r):
                    said = figure.answer(lang, r, "kind")
                    self.assertTrue(said.startswith(starts[code][r.comparison]))
                    head = said.split(":")[0]
                    self.assertEqual(starts[code]["exaggerate"].lower() in head.lower(),
                                     r.comparison in ("metaphor", "exaggerate"))

    def test_ukrainian_examples(self):
        """The examples of the module's docstring, word for word."""
        lang = load("uk")
        r = Record("as", "heavy", "stone", "bag", a=MARTA, yes=False)
        self.assertEqual(figure.render(lang, r), "\n".join([
            "Сумка Марти була важка, як камінь.",
            "> Що означає «важка, як камінь»?",
            "< Дуже важка.",
            "> Чому сумку Марти порівнюють з каменем?",
            "< Бо камінь дуже важкий.",
            "> Чи була сумка Марти легка?",
            "< Ні.",
            "> «Важка, як камінь» — це порівняння, метафора, уособлення чи перебільшення?",
            "< Порівняння: у ньому є слово «як»."]))
        r = Record("exaggerate", "thousand", a=MARTA, b=PETRO, yes=False)
        self.assertEqual(figure.render(lang, r), "\n".join([
            "Петро знову прийшов пізно. Марта сказала: «Я тобі тисячу разів казала!»",
            "> Що означає «тисячу разів»?",
            "< Дуже багато разів.",
            "> Чому Марта сказала «тисячу разів»?",
            "< Бо хотіла, щоб Петро знав, що вона казала йому це дуже багато разів.",
            "> Чи казала Марта це Петрові лише один раз?",
            "< Ні.",
            "> «Тисячу разів» — це порівняння, метафора, уособлення чи перебільшення?",
            "< Перебільшення: Марта сказала більше, ніж було насправді."]))

    def test_language_details(self):
        """«Зі снігом» and «у полі» by euphony; English asks with the base
        form; Spanish says a state with «estaba» and a kind with «era»."""
        uk, en, es = load("uk"), load("en"), load("es")
        snow = Record("as", "white", "snow", "cup", a=MARTA)
        self.assertIn("зі снігом", figure.question(uk, snow, "why"))
        field = Record("metaphor", "sea", thing="flower", place="field", a=PETRO)
        self.assertIn("У полі було море квіток.", figure.said(uk, field))
        swim = Record("like", "swim", a=1)
        self.assertRegex(figure.question(en, swim, "yesno"), r"^Did \w+ swim well\?$")
        self.assertIn("estaba fría", figure.said(es, Record("as", "cold", "ice", "soup", a=1)))
        self.assertIn("era pesada", figure.said(es, Record("as", "heavy", "stone", "bag", a=1)))
        self.assertIn("¿Estaba blanda", figure.question(es, Record("as", "hard", "stone", "pear", a=1),
                                                         "yesno", False))


class Validator(unittest.TestCase):
    def test_clean(self):
        for code in LANGS:
            with self.subTest(code=code):
                self.assertEqual(audit.figuring(load(code)), [])

    def test_wrong_answer_caught(self):
        lang = load("uk")
        made = figure.records(lang)
        r, text = made[0]
        broken = text.replace("< Дуже важка.", "< Дуже легка.")
        with mock.patch.object(figure, "records", return_value=[(r, broken)] + made[1:]):
            found = validate.figures(lang)
        self.assertTrue(any("answered «< Дуже легка.»" in f for f in found), found)

    def test_yes_no_flipped_caught(self):
        lang = load("uk")
        made = figure.records(lang)
        r, text = made[0]
        flipped = figure.render(lang, replace(r, yes=not r.yes)).replace(
            "< Так.", "< X.").replace("< Ні.", "< Так.").replace("< X.", "< Ні.")
        with mock.patch.object(figure, "records", return_value=[(r, flipped)] + made[1:]):
            found = validate.figures(lang)
        self.assertTrue(any("the text gives" in f for f in found), found)

    def test_unbalanced_caught(self):
        lang = load("uk")
        made = [(r, t) for r, t in figure.records(lang) if r.kind != "like" or r.yes]
        with mock.patch.object(figure, "records", return_value=made):
            found = validate.figures(lang)
        self.assertTrue(any(f.startswith("figure: like asks yes") for f in found), found)

    def test_text_of_no_figure_caught(self):
        lang = load("uk")
        made = figure.records(lang)
        r, text = made[0]
        changed = text.replace("як камінь.", "як лід.", 1)
        with mock.patch.object(figure, "records", return_value=[(r, changed)] + made[1:]):
            found = validate.figures(lang)
        self.assertTrue(any("reads as 0 figures" in f for f in found), found)


if __name__ == "__main__":
    unittest.main()
