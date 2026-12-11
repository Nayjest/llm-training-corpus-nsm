"""Plans as data: actions told in sentences, and a search for the steps (knowledge/planning.kg).

    python test_planning.py
    PLANBENCH=path/to/LLMs-Planning/plan-bench python test_planning.py     # also PlanBench
"""
import os
import unittest
from pathlib import Path

from kg import KG

HERE = Path(__file__).resolve().parent
KG_ = KG()

# A light that a switch turns on, and a door that opens only when it is light.
ROOM = """To perform Press action, the following facts need to be true: Dark, Switch object.
Once Press action is performed the following facts will be true: Light.
Once Press action is performed the following facts will be false: Dark.
To perform Open action, the following facts need to be true: Light, Shut object.
Once Open action is performed the following facts will be true: Open object.
Once Open action is performed the following facts will be false: Shut object.
To perform Move action, the following facts need to be true: Open other object, Object In other object.
Once Move action is performed the following facts will be true: Object Out other object.
Once Move action is performed the following facts will be false: Object In other object."""

BLOCKS = (HERE / "scenarios" / "planbench_format" / "blocksworld_domain.txt").read_text(encoding="utf-8")


def plan(*sentences):
    s = KG_.story()
    for text in sentences:
        for x in filter(None, (y.strip() for y in text.splitlines())):
            assert KG_.hear(s, x) == "", x
    return KG_.ask("What is my plan?", s)


class Plans(unittest.TestCase):
    def test_steps_in_order(self):
        got = plan(ROOM, "As initial conditions I have that, dark, switch object w, shut object d "
                         "and object box in object d.",
                   "My goal is to have that object box out object d.")
        self.assertEqual(got, "press w, open d, move box d")

    def test_one_step(self):
        got = plan(ROOM, "As initial conditions I have that, light, shut object d and object box in object d.",
                   "My goal is to have that open object d.")
        self.assertEqual(got, "open d")

    def test_impossible(self):
        got = plan(ROOM, "As initial conditions I have that, dark, shut object d and object box in object d.",
                   "My goal is to have that open object d.")     # no switch: it never gets light
        self.assertEqual(got, "impossible")

    def test_blocks_shortest(self):
        got = plan(BLOCKS, "As initial conditions I have that, the red block is clear, the yellow block is clear, "
                           "the hand is empty, the red block is on top of the blue block, the yellow block is on "
                           "top of the orange block, the blue block is on the table and the orange block is on "
                           "the table.",
                   "My goal is to have that the orange block is on top of the red block.")
        self.assertEqual(got, "unstack yellow orange, put-down yellow, pick-up orange, stack orange red")

    def test_a_tower(self):
        got = plan(BLOCKS, "As initial conditions I have that, the red block is clear, the blue block is clear, "
                           "the orange block is clear, the hand is empty, the red block is on the table, "
                           "the blue block is on the table and the orange block is on the table.",
                   "My goal is to have that the red block is on top of the blue block and "
                   "the blue block is on top of the orange block.")
        self.assertEqual(got, "pick-up blue, stack blue orange, pick-up red, stack red blue")


@unittest.skipUnless(os.environ.get("PLANBENCH"), "set PLANBENCH to the plan-bench folder")
class PlanBench(unittest.TestCase):
    def test_every_plan_right_and_shortest(self):
        from planbench import run
        for name in ("mystery_blocksworld", "blocksworld", "mystery_blocksworld_3", "blocksworld_3"):
            tally, lengths, fails, _ = run(KG_, Path(os.environ["PLANBENCH"]), name)
            self.assertEqual(tally["right"], tally["asked"], f"{name}: {fails[:3]}")
            self.assertEqual(lengths["longer"], 0, name)


if __name__ == "__main__":
    unittest.main()
