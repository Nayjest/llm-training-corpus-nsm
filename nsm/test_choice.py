"""python -m unittest nsm.test_choice

Freedom, an order, a rule and a choice (pack choice), and the text says
the reason. A free Saturday ends at the cinema because it rains or in
the park because she likes it more; the boss orders Saturday work, and
he goes for fear of being fired or says no because he promised his
parents; a «no swimming» sign is obeyed because it must be dangerous, or
not because he wants to swim, and the current teaches him why; of two
jobs he takes the one near home for his daughter or the one in the
centre for the money. Each "why" is answered by the reason the text
gave, the boss is the one who gave the order, and «does he work near
home» is «yes» as often as «no».
"""

from __future__ import annotations

import random
import unittest
from collections import Counter

from nsm.core.realize import Language
from nsm.core.story import Ask, Library, generate

LANGS = tuple(Language.available())
SEEDS = 40
SCENARIOS = ("day_off", "made_to_work", "swim_sign", "choose_job")


class Choice(unittest.TestCase):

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

    def test_a_free_day_chosen_by_the_weather_or_the_liking(self):
        self.branches("day_off", "choose_cinema", "choose_park")
        self.whys("day_off", {("choose_cinema", "see_rain"), ("choose_park", "like_park")})
        for scene in self.scenes["day_off"]:
            preds = [p.pred for p in scene.props]
            cinema = "choose_cinema" in preds
            self.assertEqual(preds[:3], ["free_saturday", "could_go", "like_park"])
            self.assertEqual({"see_rain", "watch_comedy"} <= set(preds), cinema)
            self.assertEqual("walk_park" in preds, not cinema)
            for q in scene.questions:
                if q.kind is Ask.WHO:
                    self.assertIn(q.about.pred, ("choose_cinema", "choose_park"))

    def test_made_to_work_by_fear_or_a_no_for_a_promise(self):
        self.branches("made_to_work", "go_work", "refuse_work")
        self.whys("made_to_work", {("go_work", "fear_fired"), ("refuse_work", "promised_parents")})
        for scene in self.scenes["made_to_work"]:
            preds = [p.pred for p in scene.props]
            went = "go_work" in preds
            self.assertEqual(preds[:3], ["plan_parents", "order_work", "not_want_work"])
            self.assertEqual({"fear_fired", "call_parents"} <= set(preds), went)
            self.assertEqual({"promised_parents", "boss_angry", "visit_parents"} <= set(preds),
                             not went)
            order = next(p for p in scene.props if p.pred == "order_work")
            self.assertEqual(order.arg("agent").object, "boss")
            for q in scene.questions:
                if q.kind is Ask.WHO:
                    self.assertEqual((q.about.pred, q.entity), ("order_work", order.arg("agent")))

    def test_the_boss_is_a_man_or_a_woman(self):
        bosses = {"uk": ("Начальник", "Начальниця"), "pl": ("Szef", "Szefowa"),
                  "es": ("el jefe", "la jefa"), "en": ("the boss", "the boss"),
                  "de": ("Chef", "Chefin"), "fr": ("patron", "patronne")}
        for code in LANGS:
            told = " ".join(self.told[code]["made_to_work"])
            for word in bosses[code]:
                self.assertIn(word, told, code)

    def test_a_sign_obeyed_for_the_danger_or_not_for_the_wish(self):
        self.branches("swim_sign", "obey_sign", "swim_anyway")
        self.whys("swim_sign", {("obey_sign", "think_danger"), ("swim_anyway", "want_swim")})
        for scene in self.scenes["swim_sign"]:
            preds = [p.pred for p in scene.props]
            obeyed = "obey_sign" in preds
            self.assertEqual(preds[:3], ["hot_lake", "see_sign", "want_swim"])
            self.assertEqual({"think_danger", "swim_beach"} <= set(preds), obeyed)
            self.assertEqual({"current_carry", "swim_back", "understand_sign"} <= set(preds),
                             not obeyed)
        signs = {"uk": "«Купатися заборонено»", "pl": "„Kąpiel zabroniona”",
                 "es": "«Prohibido bañarse»", "en": "“No swimming",
                 "de": "„Baden verboten“", "fr": "« Baignade interdite »"}
        for code in LANGS:
            for text in self.told[code]["swim_sign"]:
                self.assertIn(signs[code], text, code)

    def test_a_job_near_home_or_in_the_centre(self):
        self.branches("choose_job", "choose_near", "choose_centre")
        self.whys("choose_job", {("choose_near", "want_near"), ("choose_centre", "want_save")})
        found = set()
        for scene in self.scenes["choose_job"]:
            preds = [p.pred for p in scene.props]
            near = "choose_near" in preds
            self.assertEqual("walk_work" in preds, near)
            self.assertEqual({"want_save", "bus_work"} <= set(preds), not near)
            for q in scene.questions:
                if q.kind is Ask.YESNO and q.about.pred in ("work_near", "not_work_near"):
                    self.assertEqual(q.yes, (q.about.pred == "work_near") == near)
                    found.add((q.about.pred, q.yes))
        self.assertEqual(found, {(s, yes) for s in ("work_near", "not_work_near") for yes in (True, False)})


class Time(unittest.TestCase):
    """«When» and «what happened next» ask of events, in every scenario:
    never of a state («О якій порі дня Ірина більше любила парк?»), never
    of a step that says its own time («…ввечері сусідка дала…?»), and
    never answered «unknown»: «when» only where the text says when."""

    def test_time_is_asked_of_events(self):
        library = Library.load(None)
        asked = Counter()
        for name in library.scenarios:
            for seed in range(SEEDS):
                scene = generate(library, random.Random(seed), name)
                timed = any(p.day or p.action and library.actions[p.action].timed
                            for p in scene.props)
                for q in scene.questions:
                    if q.kind is Ask.WHEN:
                        action = library.actions[q.about.action]
                        self.assertFalse(action.state or action.timed, (name, action.id))
                        self.assertFalse(timed and not q.about.day, name)
                        asked[bool(q.about.day)] += 1
                    if q.kind is Ask.NEXT:
                        for p in (q.about, q.other):
                            self.assertFalse(library.actions[p.action].state, (name, p.action))
        self.assertEqual(asked[False], 0)            # «when» only where the text says when
        self.assertGreater(asked[True], 0)
        self.assertGreater(asked[True], asked[False])


if __name__ == "__main__":
    unittest.main()
