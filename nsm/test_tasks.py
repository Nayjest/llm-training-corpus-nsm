"""python -m unittest nsm.test_tasks

A task, a way that fails and why, then the way that works (pack tasks):
"why" is answered by the reason the first way failed, the child who
found the way ends glad, and a noun after a preposition keeps its case
where a pronoun takes a form of its own («на коробку», «на неї»).
"""

from __future__ import annotations

import random
import unittest

from nsm.core.realize import Language
from nsm.core.story import Ask, Library, generate

LANGS = tuple(Language.available())


class Tasks(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        library = Library.load(None)
        cls.scenes = {name: [generate(library, random.Random(seed), name) for seed in range(12)]
                      for name in ("reach_by_chair", "cold_walk")}

    def whys(self, name):
        return [q for scene in self.scenes[name] for q in scene.questions if q.kind is Ask.WHY]

    def test_why_is_the_failed_way(self):
        reach, cold = self.whys("reach_by_chair"), self.whys("cold_walk")
        self.assertTrue(reach and cold)
        self.assertEqual({(q.about.pred, q.cause.pred) for q in reach},
                         {("cannot_take", "be_high")})
        self.assertEqual({(q.about.pred, q.cause.pred) for q in cold},
                         {("be_cold", "go_out_without")})
        uk = Language.load("uk")
        for q in cold:
            _, answer = uk.question(q)
            self.assertRegex(answer, r"^Бо \w+ вийш(ов|ла) надвір без \w+\.$")

    def test_who_found_the_way_ends_glad(self):
        feelings = [q for scene in self.scenes["reach_by_chair"] for q in scene.questions
                    if q.kind is Ask.FEEL]
        self.assertTrue(feelings)
        self.assertTrue(all(q.good for q in feelings))
        # dressed and warm at the end: «Чи Андрію холодно? — Ні»; walked
        # on without the hat: «Так» — and both «so» and «but» come
        found = set()
        for scene in self.scenes["cold_walk"]:
            preds = [p.pred for p in scene.props]
            stayed = "walk_cold" in preds
            self.assertNotEqual(stayed, "put_on" in preds)
            for q in scene.questions:
                if q.kind is Ask.YESNO and q.about.pred in ("be_cold", "be_warm"):
                    self.assertEqual(q.yes, (q.about.pred == "be_cold") == stayed)
                    found.add(q.yes)
        self.assertEqual(found, {True, False})

    def test_a_noun_after_a_preposition(self):
        stood = [next(p for p in scene.props if p.pred == "stand_on")
                 for scene in self.scenes["reach_by_chair"]]
        words = {"uk": {"box": ("коробку", "неї"), "chair": ("стілець", "нього")},
                 "es": {"box": ("caja", "ella"), "chair": ("silla", "ella")}}
        for code, expected in words.items():
            lang = Language.load(code)
            for prop in stood:
                thing = prop.args["patient"]
                noun, pronoun = expected[thing.object]
                self.assertTrue(lang.noun(thing, "objp" if code == "uk" else "genp")
                                .endswith(noun), code)
                self.assertEqual(lang.pronoun(thing, "objp" if code == "uk" else "genp"),
                                 pronoun, code)
        for code in LANGS:
            lang = Language.load(code)
            for scene in self.scenes["reach_by_chair"]:
                self.assertNotIn("на коробка", lang.render(scene, rng=random.Random(0)), code)


if __name__ == "__main__":
    unittest.main()
