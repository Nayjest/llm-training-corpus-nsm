"""python -m unittest nsm.test_typos

A typed question's one slip (core/typos.py): two letters swapped, one
dropped or one doubled, in one frame word, one typed question in five;
read back as the question the grammar asks.
"""

from __future__ import annotations

import unittest

from nsm.core import about, chatfacts, known, typos
from nsm.core.realize import Language

LANGS = ("uk", "en", "es", "pl")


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


if __name__ == "__main__":
    unittest.main()
