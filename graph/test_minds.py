"""Minds as data: what each person believes is what they saw (knowledge/minds.kg).

    python test_minds.py
    TOMI=path/to/tomi_balanced_story_types python test_minds.py     # also the ToMi test set
"""
import os
import unittest
from pathlib import Path

from babi import run
from kg import KG
from tomi import score

HERE = Path(__file__).resolve().parent
OWN = HERE / "scenarios" / "tomi_format"
KG_ = KG()

SALLY_ANNE = ["Sally entered the kitchen.", "Anne entered the kitchen.",
              "The marble is in the basket.", "Sally exited the kitchen.",
              "Anne moved the marble to the box."]


def hear(lines):
    s = KG_.story()
    for x in lines:
        KG_.hear(s, x)
    return s


class Minds(unittest.TestCase):
    def test_own_stories(self):
        for f in sorted(OWN.glob("*.txt")):
            right, asked, unread, fails = run(KG_, f.read_text(encoding="utf-8"))
            self.assertFalse(unread, f.name)
            self.assertEqual(right, asked, f"{f.name}: {[x[1:] for x in fails]}")

    def test_false_belief(self):
        s = hear(SALLY_ANNE)
        self.assertEqual(KG_.hear(s, "Where will Sally look for the marble?"), "basket")
        self.assertEqual(KG_.hear(s, "Where is the marble really?"), "box")

    def test_a_belief_is_revised_with_what_she_saw(self):
        """Take back "Sally exited": she was there, saw the move, and believes the box."""
        s = hear(SALLY_ANNE)
        (t, *rest), = [a for a, _ in s.query("unplace", None, "sally", "kitchen")]
        KG_.withdraw(s, "unplace", t, *rest)
        self.assertEqual(KG_.hear(s, "Where will Sally look for the marble?"), "box")
        self.assertEqual(KG_.hear(s, "Where does Anne think that Sally searches for the marble?"), "box")

    def test_minds_are_made_only_when_asked_about(self):
        s = hear(SALLY_ANNE)
        self.assertFalse(s.query("mind", None, None))


@unittest.skipUnless(os.environ.get("TOMI"), "set TOMI to the folder of tomi_balanced_story_types")
class ToMi(unittest.TestCase):
    """The released ToMi test set. Every kind of question is answered from who saw what;
    the misses are all second-order questions labelled "true belief" where, by who was
    in the room, the person asked about has not seen the change (see REPORT.md)."""

    def test_tomi_test_set(self):
        folder = Path(os.environ["TOMI"])
        by, fails, unread = score(KG_, folder / "fb_all_test.txt", folder / "fb_all_test.trace")
        self.assertEqual(unread, 0)
        for (group, name), (right, total) in by.items():
            if group == "question" and name != "second order, true belief":
                self.assertEqual(right, total, name)
        self.assertEqual(set(fails), {"second order, true belief"})
        for story, line, answer, got, trace in fails["second order, true belief"]:
            self.assertTrue(trace[-2].endswith("no_tom"))       # the label is where the thing really is


if __name__ == "__main__":
    unittest.main()
