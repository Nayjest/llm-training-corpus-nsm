"""python -m unittest nsm.test_ethics

Honesty, duty, fairness and a friend who stole (pack ethics), and the
text says the reason. A found wallet goes back to its owner because
keeping it would be stealing, or is kept and goes back late because of
a guilty conscience; a doctor called in on a party evening goes to the
hospital because it is a doctor's duty, or to the party because he
wanted to and leaves it for the hospital; a share of the pay goes to
the one who picked more because she did, or is taken and given back
because she said it was not fair; a friend who took money from the till
is talked to first because she is a friend, or told on because stealing
is wrong. Each "why" is answered by the reason the text gave, the
neighbour paid and the boss missed the money, and «does she still work
at the shop» is «yes» as often as «no».
"""

from __future__ import annotations

import random
import unittest

from nsm.core.realize import Language
from nsm.core.story import Ask, Library, generate

LANGS = tuple(Language.available())
SEEDS = 40
SCENARIOS = ("found_wallet", "doctor_duty", "fair_pay", "friend_stole")


class Ethics(unittest.TestCase):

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

    def said(self, name, pred, words):
        """A line every scene of `name` with `pred` says, in each language."""
        for code in LANGS:
            for scene, text in zip(self.scenes[name], self.told[code][name]):
                if pred in [p.pred for p in scene.props]:
                    self.assertIn(words[code], text, code)

    def test_a_wallet_returned_for_honesty_or_late_for_conscience(self):
        self.branches("found_wallet", "return_wallet", "keep_money")
        self.whys("found_wallet", {("return_wallet", "think_steal"),
                                   ("return_late", "bad_conscience")})
        for scene in self.scenes["found_wallet"]:
            preds = [p.pred for p in scene.props]
            honest = "return_wallet" in preds
            self.assertEqual(preds[0], "found_purse")
            self.assertEqual({"think_steal", "thank_honest"} <= set(preds), honest)
            self.assertEqual({"see_owner", "bad_conscience", "return_late"} <= set(preds),
                             not honest)

    def test_a_doctor_goes_for_the_duty_or_to_the_party_for_the_wish(self):
        self.branches("doctor_duty", "go_hospital", "go_party")
        self.whys("doctor_duty", {("go_hospital", "think_duty"), ("go_party", "want_party")})
        for scene in self.scenes["doctor_duty"]:
            preds = [p.pred for p in scene.props]
            dutiful = "go_hospital" in preds
            self.assertEqual(preds[:4], ["works_doctor", "plan_party", "hospital_call", "want_party"])
            self.assertEqual({"think_duty", "help_night"} <= set(preds), dutiful)
            self.assertEqual({"no_joy", "leave_party"} <= set(preds), not dutiful)
        self.said("doctor_duty", "think_duty", {"uk": "обов'язок лікаря", "pl": "obowiązek lekarza",
                                  "es": "la obligación de un médico", "en": "a doctor's duty",
                                  "de": "die Pflicht eines Arztes", "fr": "le devoir d'un médecin"})

    def test_a_share_given_for_the_work_or_back_after_a_protest(self):
        self.branches("fair_pay", "give_fair", "give_more")
        self.whys("fair_pay", {("give_fair", "picked_more"), ("give_more", "say_unfair")})
        for scene in self.scenes["fair_pay"]:
            preds = [p.pred for p in scene.props]
            fair = "give_fair" in preds
            # the reason stands just before the choice, after the pay
            self.assertEqual(preds[:3], ["pick_apples", "pay_both", "picked_more"])
            self.assertEqual("say_deserve" in preds, fair)
            self.assertEqual({"take_more", "say_unfair"} <= set(preds), not fair)
            pay = next(p for p in scene.props if p.pred == "pay_both")
            self.assertEqual(pay.arg("agent").object, "neighbour")
            for q in scene.questions:
                if q.kind is Ask.WHO:
                    self.assertEqual((q.about.pred, q.entity), ("pay_both", pay.arg("agent")))

    def test_a_friend_talked_to_first_or_told_on(self):
        self.branches("friend_stole", "talk_first", "tell_boss")
        self.whys("friend_stole", {("talk_first", "friend_side"), ("tell_boss", "stealing_bad")})
        found = set()
        for scene in self.scenes["friend_stole"]:
            preds = [p.pred for p in scene.props]
            loyal = "talk_first" in preds
            self.assertEqual(preds[:4], ["work_shop", "see_take", "boss_missing", "not_know"])
            # the reason acted on is said last, just before the act its «so» joins
            self.assertEqual(preds[4:6], ["law_first", "friend_side"] if loyal
                             else ["friend_side", "stealing_bad"])
            self.assertEqual("return_money" in preds, loyal)
            self.assertEqual("get_fired" in preds, not loyal)
            boss = next(p for p in scene.props if p.pred == "boss_missing").arg("agent")
            self.assertEqual(boss.object, "boss")
            for q in scene.questions:
                if q.kind is Ask.WHO:
                    self.assertEqual((q.about.pred, q.entity), ("boss_missing", boss))
                if q.kind is Ask.YESNO and q.about.pred in ("still_works_shop", "not_works_shop"):
                    self.assertEqual(q.yes, (q.about.pred == "still_works_shop") == loyal)
                    found.add((q.about.pred, q.yes))
        self.assertEqual({yes for _, yes in found}, {True, False})

    def test_a_person_after_a_verb_is_a_clitic_in_spanish(self):
        """«la vio sacar dinero», not «vio a ella sacar dinero»."""
        for name in SCENARIOS:
            for text in self.told["es"][name]:
                self.assertNotRegex(text, r"\ba (?:él|ella)\b", name)

    def test_english_asks_both_joined_verbs_in_the_base_form(self):
        """«Why did Tom track down Anna and return the wallet to her?»"""
        asked = [line for name in SCENARIOS for text in self.told["en"][name]
                 for line in text.splitlines() if line.startswith(("> Why did", "> Did"))]
        self.assertTrue(asked)
        for line in asked:
            self.assertNotRegex(line, r"\band (?:returned|apologized|went|took)\b", line)


if __name__ == "__main__":
    unittest.main()
