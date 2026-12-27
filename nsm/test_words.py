"""python -m unittest nsm.test_words

A name that says what a thing is for: every language asks what each of
its `named_for` names is for and what a thing for it is called, the
validator answers both from the one entry the question says, and the
audit finds the word a name is made from in the name.
"""

from __future__ import annotations

import unittest
from unittest import mock

from nsm import audit, validate
from nsm.core import words
from nsm.core.realize import Language
from nsm.core.story import Library


class NamedFor(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.library = Library.load(None)

    def test_every_name_asked_both_ways(self):
        for code in tuple(Language.available()):
            lang = Language.load(code)
            asked = [(q.op, q.text) for q, _ in words.records(lang, self.library)
                     if q.op in ("for_what", "called")]
            names = [named["word"] for named in lang.words["named_for"]]
            self.assertEqual(sorted(asked), sorted((op, w) for w in names
                                                   for op in ("for_what", "called")), code)

    def test_records(self):
        lang = Language.load("uk")
        said = {text for q, text in words.records(lang, self.library)
                if q.op in ("for_what", "called")}
        self.assertIn("> Для чого цукорниця?\n< Для цукру.", said)
        self.assertIn("> Як називається посудина для цукру?\n< Цукорниця.", said)

    def test_wrong_answer_caught(self):
        lang = Language.load("uk")
        real = words.render

        def swapped(lang, q):
            return real(lang, q).replace("< Для цукру.", "< Для солі.")
        with mock.patch.object(words, "render", swapped):
            found = validate.wordings(lang, self.library)
        self.assertEqual(found, ["words: «> Для чого цукорниця?\n< Для солі.»"])

    def test_name_made_from_its_word(self):
        made = {"what": "посудина", "for": "для цукру"}
        self.assertEqual(audit.named_for([]),
                         [f"words named_for: 0 names, fewer than {audit.NAMED_FOR}"])
        plenty = [{"word": f"цукорниця{i}", "base": "цукор", "what": "посудина",
                   "for": f"для цукру {i}"} for i in range(audit.NAMED_FOR)]
        self.assertEqual(audit.named_for(plenty), [])
        self.assertEqual(audit.named_for(plenty + [{"word": "чайник", "base": "кава", **made}]),
                         ["words named_for «чайник»: does not show «кава»"])
        # an accent aside: «jabonera» is made from «jabón»
        self.assertEqual(audit.named_for(plenty + [{"word": "una jabonera", "name": "jabonera",
                                                    "what": "el platito", "for": "para el jabón",
                                                    "base": "jabón"}]), [])


if __name__ == "__main__":
    unittest.main()
