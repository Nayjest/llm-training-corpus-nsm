"""python -m unittest nsm.test_social

What others did, think or will think moves someone (pack social), and
the text says it. A favour is returned because she helped him move, or
refused because he is tired, and then she is hurt; friends call him
across on red, and he runs for fear of seeming afraid or waits because
it is dangerous; the neighbour lends the ladder to one known to give
things back and refuses the one known not to; a month of morning runs
makes a habit and a pride, a week does not. Each "why" is answered by
the reason the text gave, and «has a habit» and «is it dangerous» are
«yes» as often as «no».
"""

from __future__ import annotations

import random
import unittest

from nsm.core.realize import Language
from nsm.core.story import Ask, Library, generate

LANGS = tuple(Language.available())
SEEDS = 40
SCENARIOS = ("return_favour", "peer_pressure", "good_name", "morning_run")


class Social(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        library = Library.load(None)
        cls.scenes = {name: [generate(library, random.Random(seed), name) for seed in range(SEEDS)]
                      for name in SCENARIOS}
        cls.told = {code: {name: [Language.load(code).render(scene, rng=random.Random(seed))
                                  for seed, scene in enumerate(scenes)]
                           for name, scenes in cls.scenes.items()}
                    for code in LANGS}

    def asked(self, name, kind):
        return [q for scene in self.scenes[name] for q in scene.questions if q.kind is kind]

    def branches(self, name, first, second):
        """Every scene takes exactly one of two branches, and both come."""
        taken = []
        for scene in self.scenes[name]:
            preds = [p.pred for p in scene.props]
            self.assertNotEqual(first in preds, second in preds, name)
            taken.append(first in preds)
        self.assertEqual(set(taken), {True, False}, name)

    def whys(self, name, expected):
        whys = self.asked(name, Ask.WHY)
        self.assertGreater(len(whys), SEEDS * 3 // 4, name)   # questions are capped per scene
        self.assertEqual({(q.about.pred, q.cause.pred) for q in whys}, expected, name)

    def test_a_favour_returned_or_refused(self):
        self.branches("return_favour", "help_paint", "stay_home")
        self.whys("return_favour", {("help_paint", "remember_help"), ("stay_home", "want_rest")})
        for scene in self.scenes["return_favour"]:
            # «Петро жив по сусідству з Олею» may come first, or not at all
            preds = [p.pred for p in scene.props if p.pred != "live_next_door"]
            helped = "help_paint" in preds
            self.assertEqual(preds[:3], ["helped_move_before", "ask_paint", "want_rest"])
            self.assertEqual({"remember_help", "thank_help", "reply_favour"} <= set(preds), helped)
            self.assertEqual({"paint_alone", "feel_hurt"} <= set(preds), not helped)
            asker = next(p for p in scene.props if p.pred == "ask_paint").arg("agent")
            for q in scene.questions:
                if q.kind is Ask.WHO:
                    self.assertEqual((q.about.pred, q.entity), ("ask_paint", asker))

    def test_run_across_for_the_friends_or_wait_for_the_danger(self):
        self.branches("peer_pressure", "run_red", "wait_green")
        self.whys("peer_pressure", {("run_red", "fear_seem_afraid"), ("wait_green", "know_danger")})
        for scene in self.scenes["peer_pressure"]:
            preds = [p.pred for p in scene.props]
            ran = "run_red" in preds
            self.assertEqual(preds[:3], ["red_light", "friends_call", "know_danger"])
            self.assertEqual({"fear_seem_afraid", "near_miss", "regret_red"} <= set(preds), ran)
            self.assertEqual("cross_green" in preds, not ran)

    def test_lent_to_a_good_name_refused_to_a_bad_one(self):
        self.branches("good_name", "lend_ladder", "refuse_ladder")
        self.whys("good_name", {("lend_ladder", "known_reliable"), ("refuse_ladder", "known_unreliable")})
        for scene in self.scenes["good_name"]:
            # «У сусіда була драбина» may come first, or not at all
            preds = [p.pred for p in scene.props if p.pred != "have_ladder"]
            lent = "lend_ladder" in preds
            # the ask, then what all knew, then the answer it is the reason for
            known = "known_reliable" if lent else "known_unreliable"
            answer = "lend_ladder" if lent else "refuse_ladder"
            self.assertEqual(preds[:3], ["ask_ladder", known, answer])
            self.assertEqual("return_ladder" in preds, lent)
            self.assertEqual("see_distrust" in preds, not lent)
            asker = next(p for p in scene.props if p.pred == "ask_ladder").arg("agent")
            for q in scene.questions:
                if q.kind is Ask.WHO:
                    self.assertEqual((q.about.pred, q.entity), ("ask_ladder", asker))

    def test_a_month_makes_a_habit_a_week_does_not(self):
        self.branches("morning_run", "become_habit", "no_habit")
        self.whys("morning_run", {("become_habit", "run_month"), ("quit_run", "hard_at_first")})
        for scene in self.scenes["morning_run"]:
            preds = [p.pred for p in scene.props]
            kept = "become_habit" in preds
            self.assertEqual({"run_month", "run_unthinking", "run_ten", "feel_proud"} <= set(preds), kept)
            self.assertEqual("quit_run" in preds, not kept)
        found = set()
        for scene in self.scenes["morning_run"]:
            habit = "become_habit" in [p.pred for p in scene.props]
            for q in scene.questions:
                if q.kind is Ask.YESNO and q.about.pred in ("have_habit", "no_habit_now"):
                    self.assertEqual(q.yes, (q.about.pred == "have_habit") == habit)
                    found.add((q.about.pred, q.yes))
        self.assertEqual(found, {(s, yes) for s in ("have_habit", "no_habit_now") for yes in (True, False)})

    def test_the_friends_call_is_quoted(self):
        called = {"uk": ("«Біжи до нас!", "«Давай швидше!"),
                  "pl": ("„Chodź do nas!", "„Szybciej!"),
                  "es": ("«¡Ven con nosotros!", "«¡Date prisa!"),
                  "en": ("“Come on over!", "“Hurry up!"),
                  "de": ("„Komm rüber!", "„Schnell!"),
                  "fr": ("« Viens avec nous !", "« Dépêche-toi !")}
        for code in LANGS:
            for text in self.told[code]["peer_pressure"]:
                self.assertTrue(any(c in text for c in called[code]), (code, text))


if __name__ == "__main__":
    unittest.main()
