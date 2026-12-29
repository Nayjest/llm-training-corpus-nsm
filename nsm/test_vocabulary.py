"""The book senses' vocabulary records: genus questions offer a kind beside
the genus, and the definitions read as the language says them."""

import unittest

from nsm import concepts
from nsm.core import vocabulary
from nsm.core.realize import Language
from nsm.lexicon import senses


class Siblings(unittest.TestCase):
    def test_every_kind_is_a_noun_in_one_set(self):
        net, cards = senses.network(), concepts.loaded().cards
        seen: dict[str, int] = {}
        for n, row in enumerate(senses.yamlio.loads(vocabulary.SIBLINGS.read_text(encoding="utf-8"))):
            for kind in row:
                self.assertTrue(kind in cards or kind in net, kind)
                if kind in net:
                    self.assertEqual(net[kind].pos, "noun", kind)
                self.assertNotIn(kind, seen, f"{kind} is in two sets")
                seen[kind] = n
            for kind in row:
                for other in row:
                    if other != kind:
                        self.assertNotIn(other, vocabulary.lineage(kind), f"{kind} is a kind of {other}")

    def test_the_other_option_is_a_kind_beside_the_genus(self):
        for code in ("en", "uk"):
            lang = Language.load(code)
            for r, text in vocabulary.records(lang):
                if r.fact != "is":
                    continue
                self.assertIn(r.other, vocabulary.siblings()[r.arg], text)
                self.assertNotIn(r.other, vocabulary.lineage(r.sense), text)

    def test_a_language_offers_a_kind_it_has_a_word_for(self):
        lang = Language.load("uk")
        r = next(r for r in vocabulary.made() if r.fact == "is" and len(r.others) > 1)
        lacking = vocabulary.replace(r, others=("no_such_kind", *r.others))
        one, text = vocabulary.told(lang, lacking)
        self.assertEqual(one.other, r.others[0])
        self.assertEqual(text, vocabulary.render(lang, r))


class Someone(unittest.TestCase):
    def test_a_person_by_what_they_do_is_said_in_one_line(self):
        s = senses.network()["reader"]
        self.assertEqual(senses.lines_of("en", s), ("someone who {reads:read}",))
        self.assertEqual(senses.lines_of("uk", s), ("той, хто {читає:read}",))


class Frames(unittest.TestCase):
    """A verb says the object it takes: «коли хтось комусь допомагає»."""

    def lines(self, code: str, sense: str) -> tuple[str, ...]:
        return senses.lines_of(code, senses.network()[sense])

    def test_a_verb_says_its_own_object(self):
        self.assertEqual(self.lines("en", "assistance"),
                         ("it is what happens when someone {helps:help} someone",))
        self.assertEqual(self.lines("uk", "assistance"),
                         ("це те, що відбувається, коли хтось комусь {допомагає:help}",))
        self.assertEqual(self.lines("uk", "student"), ("той, хто щось {вивчає:study}",))
        # a verb that says none: «something» where `act` needs one
        self.assertEqual(self.lines("en", "invention"),
                         ("it is what happens when someone {invents:invent} something",))

    def test_a_clitic_goes_before_an_object_before_the_verb(self):
        self.assertEqual(self.lines("de", "recollection"),
                         ("das, was passiert, wenn jemand sich an etwas {erinnert:remember}",))
        self.assertEqual(self.lines("pl", "enjoyment"),
                         ("to, co się dzieje, kiedy ktoś się czymś {cieszy:enjoy}",))

    def test_a_separated_part_goes_after_the_object(self):
        self.assertEqual(senses.fill("de", "{X:3sg} {X:obj}", {"X": "oppose"}),
                         "{stellt sich jemandem entgegen:oppose}")
        self.assertEqual(senses.fill("de", "{X:3sg} {X:obj}", {"X": "oppose"}, plain=True),
                         "stellt sich jemandem entgegen")

    def test_a_quality_of_people_is_said_of_someone(self):
        self.assertEqual(self.lines("en", "courage"), ("how {brave} someone is",))
        self.assertEqual(self.lines("uk", "courage"), ("наскільки хтось {сміливий:brave}",))

    def test_every_object_is_the_languages_nsm(self):
        from nsm.core import meaning
        for code in ("uk", "pl", "es", "fr", "de"):
            for w in senses.words(code).values():
                if w.obj:
                    self.assertEqual(meaning.outside(code, w.obj), [], f"{code}: {w.id}: «{w.obj}»")


class Places(unittest.TestCase):
    """A place is where people do what its `for` says, not a tool they do it
    with: «У сараї можна щось запасати», not «Сараєм»."""

    def said(self, code: str, sense: str, fact: str) -> str:
        r = next(r for r in vocabulary.made() if r.sense == sense and r.fact == fact)
        return vocabulary.render(Language.load(code), r).split("\n")[0]

    def test_a_kind_of_place_is_said_where_it_is(self):
        self.assertEqual(self.said("uk", "shed", "for"), "У сараї можна щось запасати.")
        self.assertEqual(self.said("pl", "shed", "for"), "W szopie można coś przechowywać.")
        self.assertEqual(self.said("de", "shed", "for"), "In einem Schuppen kann man etwas aufbewahren.")
        # a tool is still what people do it with
        self.assertEqual(self.said("uk", "hammer", "for"), "Молотком можна по чомусь ударяти.")

    def test_a_word_says_where_one_of_it_is(self):
        self.assertEqual(self.said("uk", "kitchen", "for"), "На кухні можна готувати.")
        self.assertEqual(self.said("uk", "bridge", "for"), "По мосту можна щось перетинати.")
        self.assertEqual(self.said("uk", "factory", "where"), "На фабриці люди щось виробляють.")
        self.assertEqual(self.said("pl", "market", "in"), "Na targu jest dużo sprzedawców.")
        self.assertEqual(self.said("de", "ship", "for"), "Auf einem Schiff kann man etwas transportieren.")
        self.assertEqual(self.said("fr", "seat", "where"), "Sur un siège, les gens sont assis.")

    def test_a_things_locative_is_no_dative(self):
        forms = dict(senses.words("uk")["shed"].forms)
        self.assertEqual(forms["sg.loc"], "сараї")
        self.assertEqual(dict(senses.words("uk")["island"].forms)["sg.loc"], "острові")


if __name__ == "__main__":
    unittest.main()
