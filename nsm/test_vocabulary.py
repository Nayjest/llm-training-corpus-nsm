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


if __name__ == "__main__":
    unittest.main()
