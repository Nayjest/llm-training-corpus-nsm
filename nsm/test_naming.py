"""python -m unittest nsm.test_naming

Giving a pet a name (pack naming): the name is one of the language's own
that suits the kind of pet, said as given and called out in its forms,
and asked back; the validator replays it, and the audit wants every form
a template asks for.
"""

from __future__ import annotations

import random
import re
import unittest
from dataclasses import replace

from nsm import audit, validate
from nsm.core.realize import Language
from nsm.core.story import Ask, Concept, Library, generate

LANGS = tuple(Language.available())


class Naming(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.library = Library.load(None)
        cls.scenes = [generate(cls.library, random.Random(seed), name)
                      for name in ("name_cat", "name_dog") for seed in range(12)]

    def named(self, scene):
        give = next(p for p in scene.props if p.pred == "give_name")
        return give.args["animal"], give.args["name"]

    def test_the_name_is_asked_once(self):
        # what it is called, or whether it is called so: one of the two,
        # never both, since both ask the same name
        asked = [[q for q in scene.questions if q.kind is Ask.NAME
                  or q.kind is Ask.YESNO and q.about.pred == "be_named"]
                 for scene in self.scenes]
        self.assertTrue(all(len(qs) <= 1 for qs in asked), asked)
        self.assertIn(Ask.NAME, [q.kind for qs in asked for q in qs])
        for yes in (True, False):           # the name given, and the other one
            self.assertTrue(any(q.kind is Ask.YESNO and q.yes == yes
                                for qs in asked for q in qs), yes)

    def test_a_name_suits_the_pet(self):
        for scene in self.scenes:
            pet, name = self.named(scene)
            self.assertIs(name.concept, Concept.NAME)
            self.assertIn(name.object, self.library.objects[f"{pet.object}_name"])

    def test_the_text_says_the_name_and_asks_it_back(self):
        for code in LANGS:
            lang = Language.load(code)
            for scene in self.scenes:
                _, name = self.named(scene)
                forms = lang.pet_names[name.object]
                text = lang.render(scene, rng=random.Random(0))
                # French puts a space before «!»: «Moustache ! »
                self.assertRegex(text, re.escape(forms.get("voc", forms["nom"])) + r"\s?!", code)
                for q in scene.questions:
                    if q.kind is Ask.NAME:
                        asked, answer = lang.question(q)
                        self.assertEqual(answer, forms["nom"] + ".", code)

    def test_a_called_name_ends_the_answer(self):
        # «Бо Назар покликав пса: «Сірку!»» — the quote's «!» ends it, as in
        # the text; Spanish puts the stop after the guillemet all the same (RAE)
        why = [q for scene in self.scenes for q in scene.questions
               if q.kind is Ask.WHY and q.cause is not None and q.cause.pred == "call_pet"]
        self.assertTrue(why)
        for code in LANGS:
            lang = Language.load(code)
            for q in why:
                _, answer = lang.question(q)
                self.assertTrue(answer.endswith("!»." if code == "es" else ("!”", "!»", "!“", "! »")),
                                (code, answer))

    def test_the_validator_replays_the_name(self):
        actions = self.library.actions
        for scene in self.scenes:
            self.assertEqual(validate.names(scene, actions), [])
            pet, name = self.named(scene)
            wrong = [replace(q, entity=pet) if q.kind is Ask.NAME else q
                     for q in scene.questions]
            if wrong != list(scene.questions):      # four questions at most: maybe not asked
                self.assertTrue(validate.names(replace(scene, questions=wrong), actions))
            flipped = [replace(q, yes=not q.yes)
                       if q.kind is Ask.YESNO and q.about.pred == "be_named" else q
                       for q in scene.questions]
            if flipped != list(scene.questions):
                self.assertTrue(validate.names(replace(scene, questions=flipped), actions))
            early = replace(scene.props[0], pred="be_named", action="", moment=-1,
                            args={"animal": pet, "name": name})
            self.assertTrue(validate.names(replace(scene, props=[early, *scene.props]),
                                           actions))

    def test_the_audit_wants_every_form(self):
        lang = Language.load("uk")
        self.assertEqual(audit.pet_names(lang, self.library), [])
        names = {**lang.pet_names, "name_rex": {"nom": "Рекс", "ins": "Рексом"}}
        self.assertEqual(audit.pet_names(replace(lang, pet_names=names), self.library),
                         ["pet name name_rex: missing voc"])


if __name__ == "__main__":
    unittest.main()
