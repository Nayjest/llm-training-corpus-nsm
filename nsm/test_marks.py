"""The marks of the records (corpus.Mark): what the generator knows of a
text that the text does not say, for training (docs/proposals/generator-targets.md).
Marks never change a text, and each says what stands where it points."""

import unittest

from nsm import release
from nsm.core import pretend
from nsm.core.realize import Language

TYPES = (["pretend"], ["mind"], ["episode"], ["logic"], ["stories"], ["talk"])


def drawn(types, lang, marks):
    return release.closed(types, lang, 30, [0], marks=marks)[:80]


class TestMarks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = {(lang, t[0]): drawn(t, lang, True) for lang in ("uk", "en") for t in TYPES}

    def test_the_text_stays(self):
        for lang in ("uk", "en"):
            for types in TYPES:
                with self.subTest(lang=lang, types=types):
                    self.assertEqual([i.text for i in drawn(types, lang, False)],
                                     [i.text for i in self.items[lang, types[0]]])

    def test_a_free_mark_says_its_text(self):
        for (lang, kind), items in self.items.items():
            for item in items:
                lines = item.text.split("\n")
                for m in item.marks:
                    if m.role != "free":
                        continue
                    with self.subTest(lang=lang, kind=kind, mark=m.family, text=item.text[:60]):
                        self.assertEqual(lines[m.line][m.at:m.at + len(m.text)], m.text)
                        self.assertIn(m.text, dict(m.alts))
                        self.assertAlmostEqual(sum(p for _, p in m.alts), 1.0, places=6)

    def test_a_name_is_marked_once(self):
        for (lang, kind), items in self.items.items():
            for item in items:
                firsts = [m for m in item.marks if m.family == "name:first"]
                with self.subTest(lang=lang, kind=kind):
                    self.assertEqual(len({(m.line, m.at) for m in firsts}), len(firsts))
                    # the first mention: no name marked earlier in the text says it
                    said = [m.text for m in firsts]
                    self.assertEqual(len(said), len(set(said)), item.text)

    def test_an_answer_mark_points_at_an_answer(self):
        for (lang, kind), items in self.items.items():
            for item in items:
                answers = [l[2:] for l in item.text.split("\n") if l.startswith("< ")]
                for m in item.marks:
                    if m.role != "answer":
                        continue
                    with self.subTest(lang=lang, kind=kind, mark=m.family):
                        self.assertLess(m.answer, len(answers))
                        self.assertNotEqual(answers[m.answer], m.shortcut)

    def test_pretend(self):
        """A turned value is a free draw among the world's other values, and
        both answers are contrast; a record told as the world says it has none."""
        lang = Language.load("uk")
        agree = 0
        for r, text in pretend.records(lang):
            families = sorted(m.family for m in pretend.marks(lang, r, text))
            if pretend.family(r) == "geography":
                self.assertEqual(families, ["pretend:text", "pretend:value", "pretend:world"], text)
            elif pretend.family(r) == "science":
                world = lang.pretend["science"]["answer"]["yes" if pretend.world_holds(r.key, r.asked) else "no"]
                if pretend.science_answer(lang, r) == world:
                    agree += 1
                    self.assertEqual(families, [], text)
                else:
                    self.assertEqual(families, ["pretend:text", "pretend:world"], text)
        self.assertGreater(agree, 0)


if __name__ == "__main__":
    unittest.main()
