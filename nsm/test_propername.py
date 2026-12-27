"""python -m unittest nsm.test_propername

Proper-name records (core/propername.py) say a person's name itself. Each kind
works out what a reader of the language knows of a name: which word is
the first name, a child's surname in the form of the child's gender
(Пустовий → Пустова, Kowalski → Kowalska) or a Spanish child's two, a
name in the case a verb takes («Панові Ткачу», not «Панові Ткачеві»),
and a greeting by the title and the surname, or the first name, in the
vocative. The names come from the language's lists, train's alone,
and the held-out ones where the language is told of them.
"""

from __future__ import annotations

import re
import unittest

from nsm.core import names, propername
from nsm.core.propername import Person, Record
from nsm.core.realize import Language

LANGS = tuple(Language.available())
WORD = re.compile(r"\w+(?:['’]\w+)*")


def first(lang: Language, name: str) -> dict:
    return next(e for g in "mf" for e in lang.first_names[g] if e["name"] == name)


def family(lang: Language, surname: str) -> dict:
    return next(f for f in lang.surnames if f["m"]["name"] == surname)


def person(lang: Language, name: str, *surnames: str) -> Person:
    entry = first(lang, name)
    return Person(entry["gender"], entry, *(family(lang, s) for s in surnames))


class Kinds(unittest.TestCase):
    def test_each_language_has_its_kinds(self):
        """Every language names its people's parts, a child's surname and a
        greeting; only one that declines a name asks for it in a case."""
        for code in LANGS:
            lang = Language.load(code)
            kinds = propername.kinds(lang)
            self.assertLessEqual({"parts", "family", "address"}, set(kinds), code)
            self.assertEqual("case" in kinds, code in ("pl", "uk", "de"), code)
            made = propername.made(lang)
            self.assertEqual(len(made), propername.RECORDS * len(kinds), code)

    def test_records_are_the_same_every_run(self):
        lang = Language.load("uk")
        self.assertEqual(propername.records(lang)[:40], propername.records(lang)[:40])


class Text(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.langs = {code: Language.load(code) for code in LANGS}

    def answers(self, code: str, r: Record) -> dict[str, str]:
        lang = self.langs[code]
        return {what: propername.answer(lang, r, what) for what in propername.questions(lang, r)}

    def test_a_list_writes_a_name_in_either_order(self):
        uk, en, es = self.langs["uk"], self.langs["en"], self.langs["es"]
        r = Record("parts", (person(uk, "Олена", "Ткач"),), 1)
        self.assertEqual(propername.opening(uk, r), "У списку записано: «Ткач Олена».")
        self.assertEqual(self.answers("uk", r), {"first": "Олена.", "surname": "Ткач.",
                                                 "gender": "Жінка.", "swap": "Олена Ткач."})
        r = Record("parts", (person(en, "Anna", "Smith"),), 1)
        self.assertEqual(propername.opening(en, r), "The list says: “Smith, Anna.”")
        self.assertEqual(self.answers("en", r)["swap"], "Anna Smith.")
        r = Record("parts", (person(es, "Ana", "García", "López"),), 0)
        self.assertEqual(self.answers("es", r), {
            "first": "Ana.", "surname": "García.", "surname2": "López.", "gender": "Una mujer.",
            "swap": "García López, Ana."})

    def test_a_child_has_the_parents_surname_in_its_own_gender(self):
        for code, parent, surname, son, daughter in (
                ("uk", "Іван", "Пустовий", "Пустовий.", "Пустова."),
                ("uk", "Олена", "Ткаченко", "Ткаченко.", "Ткаченко."),
                ("pl", "Anna", "Kowalski", "Kowalski.", "Kowalska."),
                ("en", "John", "Smith", "Smith.", "Smith.")):
            lang = self.langs[code]
            kids = (Person("m", lang.first_names["m"][0]), Person("f", lang.first_names["f"][0]))
            r = Record("family", (person(lang, parent, surname), *kids))
            got = self.answers(code, r)
            self.assertEqual((got["son"], got["daughter"]), (son, daughter), code)

    def test_a_spanish_child_has_the_fathers_first_surname_and_the_mothers(self):
        es = self.langs["es"]
        father, mother = person(es, "Juan", "García", "López"), person(es, "María", "Pérez", "Ruiz")
        r = Record("family", (father, mother, person(es, "Pablo"), person(es, "Ana")), 1)
        self.assertTrue(propername.opening(es, r).startswith(
            "María Pérez Ruiz y Juan García López tienen un hijo, Pablo, y una hija, Ana."))
        self.assertEqual(self.answers("es", r), {"son": "García Pérez.", "daughter": "García Pérez."})

    def test_a_name_takes_the_case_its_verb_takes(self):
        uk, pl = self.langs["uk"], self.langs["pl"]
        r = Record("case", (person(uk, "Іван", "Ткач"), person(uk, "Наум")), 1,
                   ("thank", "talk", "invite"))
        self.assertEqual(propername.opening(uk, r), "Пан Ткач допоміг Наумові. Наум подякував йому, "
                                                "довго говорив із ним і запросив його на чай.")
        self.assertEqual(self.answers("uk", r), {"thank": "Панові Ткачу.", "talk": "З паном Ткачем.",
                                                 "invite": "Пана Ткача."})
        r = Record("case", (person(uk, "Іван", "Ткаченко"), person(uk, "Олена")), 0, ("thank",))
        self.assertEqual(self.answers("uk", r), {"thank": "Іванові Ткаченку."})
        r = Record("case", (person(uk, "Олена", "Ткаченко"), person(uk, "Наум")), 1, ("number",))
        self.assertEqual(self.answers("uk", r), {"number": "У пані Ткаченко."})
        r = Record("case", (person(pl, "Jan", "Kowalski"), person(pl, "Anna")), 1, ("thank", "number"))
        self.assertEqual(self.answers("pl", r), {"thank": "Panu Kowalskiemu.",
                                                 "number": "Od pana Kowalskiego."})

    def test_a_neighbour_is_greeted_by_a_title_a_friend_by_the_first_name(self):
        for code, polite, familiar in (
                ("uk", "Добрий день, пане Ткачу!", "Привіт, Олено!"),
                ("pl", "Dzień dobry, panie Janie!", "Cześć, Anno!"),
                ("en", "Good morning, Mr. Smith!", "Hi, Anna!"),
                ("es", "¡Buenos días, señor García!", "¡Hola, Ana!")):
            lang = self.langs[code]
            name, surname, other = {"uk": ("Іван", "Ткач", "Олена"), "pl": ("Jan", "Kowalski", "Anna"),
                                    "en": ("John", "Smith", "Anna"), "es": ("Juan", "García", "Ana")}[code]
            some = next(f["m"]["name"] for f in lang.surnames if f["m"]["name"] != surname)
            r = Record("address", (Person("m", lang.first_names["m"][0]), person(lang, name, surname),
                                   person(lang, other, some)), roles=propername.ROLES)
            self.assertEqual(self.answers(code, r), {"1": polite, "2": familiar}, code)

    def test_a_woman_is_greeted_by_her_own_title(self):
        uk, en = self.langs["uk"], self.langs["en"]
        r = Record("address", (person(uk, "Наум"), person(uk, "Олена", "Пустовий"),
                               person(uk, "Іван", "Ткач")), roles=propername.ROLES)
        self.assertEqual(self.answers("uk", r)["1"], "Добрий день, пані Пустова!")
        r = Record("address", (person(en, "John"), person(en, "Anna", "Smith"),
                               person(en, "Tom", "Brown")), roles=propername.ROLES)
        self.assertEqual(self.answers("en", r)["1"], "Good morning, Ms. Smith!")


class Names(unittest.TestCase):
    def test_train_never_shows_a_held_out_name_and_the_probe_does(self):
        for code in LANGS:
            lang = Language.load(code)
            held = {form.lower() for form in names.held_forms(lang)}
            for _, text in propername.records(lang):
                self.assertFalse(held & set(WORD.findall(text.lower())), f"{code}: {text}")
            told = propername.records(lang.with_held_names())
            shows = sum(bool(held & set(WORD.findall(t.lower()))) for _, t in told)
            self.assertEqual(shows, len(told), code)

    def test_no_two_people_of_a_record_share_a_name(self):
        for code in LANGS:
            lang = Language.load(code)
            for r in propername.made(lang):
                said = [p.first["name"] for p in r.people if p.first]
                self.assertEqual(len(said), len(set(said)), f"{code}: {r}")


if __name__ == "__main__":
    unittest.main()
