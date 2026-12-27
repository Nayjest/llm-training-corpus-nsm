"""python -m unittest nsm.test_names

A record is written with a marker where a name goes and told of people
of its own (core/names.py). Renaming changes nothing but the names: the
text read with the slots' own names, as the checks read it, is the text
the realizer always wrote, and the corpus text differs from it in the
names alone. A person is named in full the first time, in the case the
sentence asks for, by the style drawn; no two people share a form; a
child is no «пан»; the euphony chooses again next to a new name.
"""

from __future__ import annotations

import importlib
import random
import re
import unittest

from nsm import shared
from nsm.__main__ import build
from nsm.core import forms, names
from nsm.core.kinds import ONE_PASS
from nsm.core.realize import Language
from nsm.core.story import Concept, Entity, Library, Prop, generate, seeded

LANGS = tuple(Language.available())
GLAGOLITIC = re.compile("[Ⰰ-ⱟ]")

# all the records of a type are built once for the tests that read them (nsm/shared.py)
setUpModule, tearDownModule = shared.start, shared.stop


def prop(*keys: str) -> Prop:
    """People `a`, `b`… in the slots 0, 1…: a man, a woman, a man."""
    return Prop("", {k: Entity(k, Concept.PERSON, i) for i, k in enumerate(keys)})


def called(lang: Language, start: str, after: str, **parts: dict) -> names.Called:
    """A person named `start` the first time and `after` later."""
    return names.Called(names.declined(lang, start, parts), names.declined(lang, after, parts))


class Text(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.library = Library.load()
        cls.langs = {code: Language.load(code) for code in LANGS}

    def test_the_slots_names_give_the_text_written_before(self):
        """Read with the slots' own names, a marked story is the story the
        realizer writes with them: a marker is a name to it. One in a
        hundred may join a sentence the other way, where a name begins
        like a word near it («William … will»), or where a name too short
        to count as a repeated word is said twice («Ana …, y Ana», which
        its marker does not join). Every scenario: in a third of them one
        in a hundred is one story, and which third shifts with each
        scenario added."""
        for code, lang in self.langs.items():
            marked, differ, n = names.marked(lang), 0, 0
            kinds = [k for k, s in self.library.scenarios.items()
                     if lang.supports(s, self.library.actions)]
            for kind in kinds:
                for i in range(3):
                    scene = generate(self.library, seeded(5, kind, i), kind)
                    old = forms.render(lang, scene, seeded(5, kind, i, "told"))
                    new = names.plain(lang, forms.render(marked, scene, seeded(5, kind, i, "told")))
                    differ += old != new
                    n += 1
            self.assertLessEqual(differ, n // 100, code)

    def test_renaming_changes_the_names_alone(self):
        """Every record type: the corpus text and the text the checks read
        are the same once each person's forms, and a word the euphony
        changes next to them, are set aside."""
        for code, lang in self.langs.items():
            marked = names.marked(lang)
            variants = lang.naming.get("variants", {})
            for kind in ONE_PASS:
                module = importlib.import_module(f"nsm.core.{kind}")
                for j, (_, text) in enumerate(module.records(marked)[:40]):
                    people = names.cast(marked, text, random.Random(j))
                    told = names.told(marked, text, people)
                    plain = names.plain(lang, text)
                    self.assertIsNone(names.MARKER.search(told), told)
                    own = {s: names.Called(*[names._own(lang.names[s])] * 2) for s in people}
                    self.assertEqual(_masked(told, people, variants),
                                     _masked(plain, own, variants), f"{code} {kind}: {told}")

    def test_no_marker_is_left(self):
        for code in LANGS:
            for item in build(["stories", "talk", "people", "relation"], code, 60, 99, 3):
                self.assertIsNone(GLAGOLITIC.search(item.text), item.text)
                self.assertTrue(item.plain, item.type)


class People(unittest.TestCase):

    def test_a_man_s_name_declines(self):
        """A man's name that ends in a consonant has its cases, and so do
        Slavic names in «-о» and foreign ones the language declines
        («у Радка», «Pedra»); Бруно or René are said the same in every case."""
        uk, pl = Language.load("uk"), Language.load("pl")
        bare = [n["name"] for n in uk.first_names["m"]
                if "gen" not in n and not re.search(r"[аеєиіїоуюя]$", n["name"])]
        self.assertEqual(bare, [])
        for lang, name, gen in ((uk, "Радко", "Радка"), (uk, "Мірко", "Мірка"), (uk, "Карло", "Карла"),
                                (uk, "Христо", "Христа"), (pl, "Pedro", "Pedra"), (pl, "Robin", "Robina")):
            entry = next(n for n in lang.first_names["m"] if n["name"] == name)
            self.assertEqual(entry.get("gen"), gen, name)

    def test_cases_of_a_full_name(self):
        uk, pl = Language.load("uk"), Language.load("pl")
        ivan = next(n for n in uk.first_names["m"] if n["name"] == "Іван")
        olena = next(n for n in uk.first_names["f"] if n["name"] == "Олена")
        family = next(f for f in uk.surnames if f["m"]["name"] == "Ткаченко")
        man = called(uk, "{first} {surname}", "{title} {surname}", first=ivan,
                     surname=family["m"], title=uk.naming["titles"]["m"][0])
        self.assertEqual(man.first["dat"], "Іванові Ткаченку")
        self.assertEqual(man.first["genp"], "Івана Ткаченка")
        self.assertEqual(man.later["voc"], "пане Ткаченку")
        title = uk.naming["titles"]["m"][0]
        for surname, dat in (("Коваль", "панові Ковалю"), ("Кравець", "панові Кравцю"),
                             ("Гайдай", "панові Гайдаю"), ("Ткач", "панові Ткачу"),
                             ("Лукаш", "панові Лукашу"), ("Корж", "панові Коржу")):
            listed = next((f for f in uk.surnames if f["m"]["name"] == surname), None)
            if listed:
                self.assertEqual(called(uk, "{title} {surname}", "{title} {surname}",
                                        surname=listed["m"], title=title).first["dat"], dat)
        for entry in uk.surnames:     # every surname after a dative «-ові» that ends in «-еві»
            said = called(uk, "{title} {surname}", "{title} {surname}", surname=entry["m"],
                          title=title).first["dat"]
            self.assertNotRegex(said, r"[жчшщ]ю$", said)
        adjective = next(f for f in uk.surnames if f["m"]["name"] == "Пустовий")
        woman = called(uk, "{first} {surname}", "{surname}", first=olena, surname=adjective["f"])
        self.assertEqual((woman.first["gen"], woman.first["dat"], woman.first["obj"]),
                         ("Олени Пустової", "Олені Пустовій", "Олену Пустову"))
        self.assertEqual(called(uk, "{first} {surname}", "{first}", first=olena,
                                surname=family["f"]).first["ins"], "Оленою Ткаченко")
        jan = next(n for n in pl.first_names["m"] if n["name"] == "Jan")
        kowalski = next(f for f in pl.surnames if f["m"]["name"] == "Kowalski")
        pan = called(pl, "{title} {surname}", "{title} {surname}", first=jan,
                     surname=kowalski["m"], title=pl.naming["titles"]["m"][0])
        self.assertEqual((pan.first["dat"], pan.first["ins"]), ("panu Kowalskiemu", "panem Kowalskim"))
        pani = called(pl, "{title} {surname}", "{title} {surname}", first=jan,
                      surname=kowalski["f"], title=pl.naming["titles"]["f"][0])
        self.assertEqual((pani.first["gen"], pani.first["obj"]), ("pani Kowalskiej", "panią Kowalską"))

    def test_a_phrase_takes_its_pattern_whole(self):
        en, es = Language.load("en"), Language.load("es")
        john = called(en, "{first} {surname}", "{title} {surname}", first={"name": "John"},
                      surname={"name": "Smith"}, title={"name": "Mr."})
        self.assertEqual((john.first["gen"], john.later["gen"]), ("John Smith's", "Mr. Smith's"))
        juan = called(es, "{title} {first}", "{first}", first={"name": "Juan"},
                      title={"name": "don"})
        self.assertEqual((juan.first["dat"], juan.first["name"]), ("a don Juan", "don Juan"))

    def test_in_full_first_and_a_capital_where_a_sentence_starts(self):
        uk = Language.load("uk")
        marked = names.marked(uk)
        text = marked.fill("{a:nom} прийшов. {b:nom} бачила {a:obj}.", prop("a", "b"))
        family = next(f for f in uk.surnames if f["m"]["name"] == "Ткаченко")
        people = {0: called(uk, "{first} {surname}", "{title} {surname}",
                            first=uk.first_names["m"][0], surname=family["m"],
                            title=uk.naming["titles"]["m"][0]),
                  1: called(uk, "{first}", "{first}", first={"name": "Оля", "gen": "Олі"})}
        first = uk.first_names["m"][0]["name"]
        self.assertEqual(names.told(marked, text, people),
                         f"{first} Ткаченко прийшов. Оля бачила пана Ткаченка.")

    def test_the_euphony_chooses_again(self):
        uk = Language.load("uk")
        marked = names.marked(uk)
        text = marked.fill("{b:nom} і {a:nom} прийшли.", prop("a", "b"))
        olya = called(uk, "{first}", "{first}", first={"name": "Оля"})
        for him, joined in (("Тарас", "Оля й Тарас"), ("Ярослав", "Оля і Ярослав")):
            people = {0: called(uk, "{first}", "{first}", first={"name": him}), 1: olya}
            self.assertEqual(names.told(marked, text, people), joined + " прийшли.")

    def test_a_quote_is_the_line_it_quotes(self):
        """A chat that quotes a question in another language quotes it as
        it was asked: with its own euphony and the name in full, as the
        question said it the first time."""
        fr = Language.load("fr")
        marked = names.marked(fr)
        her = marked.fill("{b:nom}", prop("a", "b"))
        text = (f"> Est-ce que {her} a un chien ?\n< Oui.\n> Et {her} ?\n"
                f"< Primero me preguntaste «Est-ce que {her} a un chien ?», y al final, «Et {her} ?».")
        people = {1: called(fr, "{first} {surname}", "{first}", first={"name": "Alexandrine"},
                            surname={"name": "Dupont"})}
        self.assertEqual(names.told(marked, text, people).split("\n"), [
            "> Est-ce qu'Alexandrine Dupont a un chien ?", "< Oui.", "> Et Alexandrine ?",
            "< Primero me preguntaste «Est-ce qu'Alexandrine Dupont a un chien ?», y al final, «Et Alexandrine ?»."])

    def test_no_two_people_share_a_form(self):
        for code in LANGS:
            lang = Language.load(code)
            marked = names.marked(lang)
            text = marked.fill(" ".join(f"{{p{i}:nom}}" for i in range(10)),
                               prop(*(f"p{i}" for i in range(10))))
            # a title in every case it takes: «Herr», «Herrn»
            titles = {form for ts in lang.naming["titles"].values() for t in ts
                      for form in t.values() if isinstance(form, str)}
            for seed in range(30):
                people = names.cast(marked, text, random.Random(seed))
                seen: set[str] = set()
                for person in people.values():
                    words = {w for form in person.first.values() for w in form.split()
                             if w[:1].isupper() and w not in titles}
                    self.assertFalse(words & seen, (code, words & seen))
                    seen |= words

    def test_no_title_for_a_child_nor_for_one_addressed(self):
        uk = Language.load("uk")
        marked = names.marked(uk)
        plain = marked.fill("{a:nom} і {b:nom} прийшли.", prop("a", "b"))
        spoken = marked.fill("«{a:voc}, привіт!» — сказала {b:nom}.", prop("a", "b"))
        for seed in range(200):
            self.assertNotRegex(names.rename(marked, plain, random.Random(seed), "child"),
                                r"(?<!\w)[Пп]ані?(?!\w)")
            self.assertNotRegex(names.rename(marked, spoken, random.Random(seed)), r"«[Пп]ане ")
            family = names.rename(marked, plain, random.Random(seed), "family")
            self.assertEqual(len(family.split()), 4, family)


class Draws(unittest.TestCase):
    """A small change to a list of names makes a small change to the
    datasets: the draws that move are those of the name changed."""

    def test_a_name_taken_out_moves_its_own_draws_alone(self):
        pool = names.pools(Language.load("uk"))[0].first["m"]
        gone = len(pool) // 2
        fewer = pool[:gone] + pool[gone + 1:]
        before = [names._on_ring(pool, random.Random(i)) for i in range(5000)]
        after = [names._on_ring(fewer, random.Random(i)) for i in range(5000)]
        moved = [a for a, b in zip(before, after) if a is not b]
        self.assertTrue(moved)
        self.assertTrue(all(a is pool[gone] for a in moved))

    def test_a_name_added_takes_draws_from_the_others_alone(self):
        pool = names.pools(Language.load("en"))[0].families
        more = pool + [{"m": {"name": "Zzyzx"}, "f": {"name": "Zzyzx"}}]
        before = [names._on_ring(pool, random.Random(i)) for i in range(5000)]
        after = [names._on_ring(more, random.Random(i)) for i in range(5000)]
        moved = [b for a, b in zip(before, after) if a is not b]
        self.assertLess(len(moved), 5000 * 3 // len(pool) + 5)
        self.assertTrue(all(b is more[-1] for b in moved))

    def test_each_name_is_drawn_about_as_often(self):
        pool = names.pools(Language.load("uk"))[0].first["f"]
        rng = random.Random(0)
        drawn: dict[int, int] = {}
        for _ in range(len(pool) * 200):
            entry = names._on_ring(pool, rng)
            drawn[id(entry)] = drawn.get(id(entry), 0) + 1
        self.assertEqual(len(drawn), len(pool))
        self.assertLess(max(drawn.values()) / 200, 1.8)
        self.assertGreater(min(drawn.values()) / 200, 0.4)


def _masked(text: str, people: dict[int, names.Called], variants: dict[str, str]) -> str:
    """The text with each form of its people as «@», and a word next to
    one as «~»: the euphony may choose it again («Оля й», «Тарас устає»)."""
    found = sorted({form for p in people.values() for f in (p.first, p.later)
                    for form in f.values()}, key=len, reverse=True)
    found += [form[:1].upper() + form[1:] for form in found]
    # a word elided before a name is the word next to it: «qu'Agathe», «que Bob»
    text = re.sub("|".join(rf"(?<![\w'’])(?:\w+['’])?{re.escape(f)}(?![\w'’])" for f in found),
                  lambda m: "@" if m.group() in found else "~ @", text)
    return re.sub(r"[\w'’]+(?= @)|(?<=@ )[\w'’]+", "~", text)


class SameNames(unittest.TestCase):
    """A record with two languages tells of the same people in both: a
    first name both lists write alike, each in its own forms."""

    def test_a_pair_is_one_name_of_one_gender(self):
        for a in LANGS:
            for b in LANGS:
                if a == b:
                    continue
                la, lb = Language.load(a), Language.load(b)
                found = names.same_names(la, lb)
                self.assertGreaterEqual(min(map(len, found.values())), names.CAST, (a, b))
                for g, pairs in found.items():
                    for x, y in pairs:
                        self.assertEqual((x["gender"], y["gender"]), (g, g))
                        self.assertEqual(names.same_key(la, x["name"]), names.same_key(lb, y["name"]))

    def test_found_across_scripts(self):
        uk, en = Language.load("uk"), Language.load("en")
        self.assertEqual(names.same_key(uk, "Ілона"), names.same_key(en, "Ilona"))
        self.assertEqual(names.same_key(Language.load("es"), "Inés"), names.same_key(uk, "Інес"))

    def test_no_held_out_name(self):
        for a in LANGS:
            for b in LANGS:
                if a != b:
                    la, lb = Language.load(a), Language.load(b)
                    held_a, held_b = names.held_forms(la), names.held_forms(lb)
                    for x, y in (p for ps in names.same_names(la, lb).values() for p in ps):
                        self.assertFalse(names._forms_of(x) & held_a or names._forms_of(y) & held_b)

    def test_a_scene_told_twice_of_the_same_people(self):
        library = Library.load()
        uk, en = (names.marked(Language.load(c)) for c in ("uk", "en"))
        pairs = {(x["name"], y["name"]) for ps in names.same_names(uk, en).values() for x, y in ps}
        for i in range(20):
            scene = generate(library, seeded("same", i), "found_wallet")
            a, b = uk.render(scene, rng=seeded("same", i, "told")), en.render(scene, rng=seeded("same", i, "told"))
            told_a, told_b = names.told_both(uk, a, en, b, seeded("same", i, "names"))
            self.assertIsNone(GLAGOLITIC.search(told_a + told_b))
            said = [(x, y) for x, y in pairs if re.search(rf"\b{x}\b", told_a) and re.search(rf"\b{y}\b", told_b)]
            self.assertTrue(said, (told_a, told_b))


if __name__ == "__main__":
    unittest.main()
