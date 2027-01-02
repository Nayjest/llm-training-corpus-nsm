"""python -m unittest nsm.test_typos

A typed question's one slip (core/typos.py): two letters swapped, one
dropped or one doubled, in one frame word, one typed question in five;
read back as the question the grammar asks. A story's or a talk's
questions are typed one record in four, in every form a story takes.
"""

from __future__ import annotations

import random
import unittest

from nsm.core import about, chatfacts, forms, known, talk, typos
from nsm.core import names as roster
from nsm.core.realize import Language
from nsm.core.story import Library, generate
from nsm.validate import typed_back

LANGS = tuple(Language.available())


class Typos(unittest.TestCase):
    def test_slips(self) -> None:
        found = set(typos.variants("капітал"))
        self.assertIn("акпітал", found)        # two letters swapped
        self.assertIn("капітл", found)         # one dropped
        self.assertIn("капіттал", found)       # one doubled
        self.assertNotIn("капітал", found)

    def test_one_frame_word_slips_one_time_in_five(self) -> None:
        frame = frozenset({"what", "is", "the", "capital", "of"})
        text = "what is the capital of poland"
        said = [typos.slipped(text, frame, str(n)) for n in range(2000)]
        changed = [s for s in said if s != text]
        self.assertTrue(0.15 < len(changed) / len(said) < 0.25, len(changed))
        reader = typos.Reader([text], frame)
        for s in changed:
            diff = [(a, b) for a, b in zip(text.split(), s.split()) if a != b]
            self.assertEqual(len(diff), 1, s)
            self.assertIn(diff[0][0], {"what", "capital"})     # «is», «the», «of»: too short
            self.assertEqual(reader.read(s), text)

    def test_the_reader_takes_one_slip_in_a_frame_word_only(self) -> None:
        frame = frozenset({"what", "capital"})
        reader = typos.Reader(["what is the capital of poland"], frame)
        self.assertIsNone(reader.read("waht is the captial of poland"))    # two slips
        self.assertIsNone(reader.read("what is the capital of polnad"))   # not a frame word
        self.assertEqual(reader.read("what is the capitl of poland"), "what is the capital of poland")

    def test_a_slip_the_euphony_would_undo_is_never_drawn(self) -> None:
        uk = Language.load("uk")
        self.assertNotIn("встає", chatfacts.frame("uk", "form"))
        self.assertEqual(typos.steady(uk, frozenset({"встає", "хто"})), frozenset({"хто"}))

    def test_a_slip_keeps_a_euphonic_question_euphonic(self) -> None:
        # «de ofotball» is not French, so the names put in later would not be fitted:
        # «est-ce que Émilie» where the euphony says «est-ce qu'Émilie»
        fr = Language.load("fr")
        frame = frozenset({"est", "dans", "une", "équipe", "football"})
        text = "est-ce que lucie est dans une équipe de football"      # as marked: the name comes later
        for n in range(3000):
            said = typos.slipped(text, frame, str(n), euphonic=fr._euphonic)
            self.assertEqual(fr._euphonic(said), said, said)
        self.assertTrue(any(fr._euphonic(s) != s for s in (typos.slipped(text, frame, str(n))
                                                             for n in range(3000))))

    def test_typed_chat_questions_slip_and_read_back(self) -> None:
        for code in LANGS:
            lang = Language.load(code)
            typed = [(r, t) for r, t in known.records(lang) if r.typed]
            slipped = [t for r, t in typed if t.split("\n")[0][2:] != known.question(lang, r)]
            self.assertTrue(0.12 < len(slipped) / len(typed) < 0.25, (code, len(slipped)))
            asked = [(r, t) for r, t in about.records(lang) if r.typed]
            self.assertTrue(any(t.split("\n")[0][2:] != about.question(lang, r) for r, t in asked), code)
            made = chatfacts.made("form")
            share = sum(r.typed for r in made) / len(made)
            self.assertTrue(0.18 < share < 0.32, (code, share))


    def test_story_and_talk_questions_typed_in_every_form_read_back(self) -> None:
        library = Library.load()
        rng = random.Random(3)
        names = sorted(library.scenarios)
        scenes = [generate(library, random.Random(f"{name}/{i}"), name) for name in names for i in range(2)]
        talks = [talk.draw(library, rng) for _ in range(60)]
        for code in ("uk", "en"):
            lang = Language.load(code)
            marked = roster.marked(lang)
            slipped = 0
            for n, scene in enumerate(scenes):
                if not marked.supports(library.scenarios[scene.pattern], library.actions):
                    continue
                told = forms.render(marked, scene, random.Random(n))
                self.assertEqual(typed_back(lang, scene.pattern, told, str(n)), [])
                said = typos.typed(marked, told, str(n), always=True)
                self.assertNotEqual(said, told)
                slipped += said != typos.typed(marked, told, str(n), always=True, slips=False)
            self.assertGreater(slipped, 0, code)
            for n, said in enumerate(talks):
                told = talk.render(marked, said, random.Random(n))
                self.assertEqual(typed_back(lang, said.pattern, told, f"talk/{n}"), [])
        shares = [typos.typed(marked, "x\n> Q?", str(n)) != "x\n> Q?" for n in range(2000)]
        self.assertTrue(0.2 < sum(shares) / len(shares) < 0.3)


if __name__ == "__main__":
    unittest.main()
