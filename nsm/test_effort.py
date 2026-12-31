"""python -m unittest nsm.test_effort

Practice, getting tired, and what comes after (pack effort): whoever goes
on does it because someone cheered them or because they wanted it, and
ends glad; whoever gives up never learns, and "why" is the stopping. A
dream is far away: told it takes years, the child starts now, and "why"
is the dream, not the words. One
«so» a sentence, and a Polish «się» before its verb before a comma.
"""

from __future__ import annotations

import random
import re
import unittest

from nsm.core.realize import Language
from nsm.core.story import Ask, Library, generate

LANGS = tuple(Language.available())
SEEDS = 40


class Effort(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        library = Library.load(None)
        cls.scenes = {name: [generate(library, random.Random(seed), name) for seed in range(SEEDS)]
                      for name in ("learn_alone", "give_up_learning", "dream_far")}

    def asked(self, name, kind):
        return [q for scene in self.scenes[name] for q in scene.questions if q.kind is kind]

    def test_what_kept_them_going(self):
        whys = self.asked("learn_alone", Ask.WHY)
        self.assertTrue(whys)
        self.assertEqual({q.about.pred for q in whys}, {"keep_on"})
        self.assertEqual({q.cause.pred for q in whys}, {"cheer", "want_learn"})
        for scene in self.scenes["learn_alone"]:
            cheered = any(p.pred == "cheer" for p in scene.props)
            for q in scene.questions:
                if q.kind is Ask.WHY:
                    self.assertEqual(q.cause.pred, "cheer" if cheered else "want_learn")

    def test_who_goes_on_learns_and_is_glad(self):
        for scene in self.scenes["learn_alone"]:
            preds = [p.pred for p in scene.props]
            self.assertLess(preds.index("want_quit"), preds.index("keep_on"))
            self.assertEqual(preds[-2:], ["learn_finally", "feel_good"])
        feelings = self.asked("learn_alone", Ask.FEEL)
        self.assertTrue(feelings)
        self.assertTrue(all(q.good for q in feelings))

    def test_who_gives_up_never_learns(self):
        whys = self.asked("give_up_learning", Ask.WHY)
        self.assertTrue(whys)
        self.assertEqual({(q.about.pred, q.cause.pred) for q in whys},
                         {("never_learned", "give_up")})
        uk = Language.load("uk")
        for q in whys:
            question, answer = uk.question(q)
            self.assertRegex(question, r"(?:(?:[Чч]ому|[Чч]ого|причини) \w+ так і не навчи(вся|лася) [\w ]+[?.]|^\w+ так і не навчи(вся|лася) [\w ]+\. Чому\?)$")
            self.assertRegex(answer, r"^Бо \w+ переста(в|ла) вправлятися\.$")
        for scene in self.scenes["give_up_learning"]:
            self.assertNotIn("learn_finally", [p.pred for p in scene.props])

    def test_the_end_asks_the_skill_not_the_tiredness(self):
        # a job done to the end: «Чи Віктор уміє малювати? — Так»; given
        # up: «Ні». The tiredness was a moment of the practice, never asked
        for name, can in (("learn_alone", True), ("give_up_learning", False)):
            yesno = self.asked(name, Ask.YESNO)
            self.assertEqual({q.about.pred for q in yesno}, {"can_skill", "cannot_skill"})
            for q in yesno:
                self.assertEqual(q.yes, can == (q.about.pred == "can_skill"), name)

    def test_a_dream_is_why_one_starts_now(self):
        whys = self.asked("dream_far", Ask.WHY)
        self.assertEqual(len(whys), SEEDS)
        self.assertEqual({(q.about.pred, q.cause.pred) for q in whys},
                         {("start_study", "dream")})
        callings = {next(p for p in scene.props if p.pred == "dream").args["skill"].object
                    for scene in self.scenes["dream_far"]}
        self.assertEqual(callings, {"heal", "teach_children", "fly_plane"})
        uk = Language.load("uk")
        for q in whys:
            _, answer = uk.question(q)
            self.assertRegex(answer, r"^Бо \w+ мрія(в|ла) (лікувати людей|навчати дітей|керувати "
                                     r"літаком), коли виросте\.$")

    def test_one_so_a_sentence(self):
        so = {"en": r"\bso\b", "uk": r"\b(тому|тож)\b", "pl": r"\b(dlatego|więc)\b",
              "es": r"\b(por eso|así que)\b", "de": r"\b(deshalb|darum|deswegen|daher|also)\b",
              "fr": r"\b(c'est pourquoi|donc|alors)\b"}
        for code in LANGS:
            lang = Language.load(code)
            for name, scenes in self.scenes.items():
                for seed, scene in enumerate(scenes):
                    story = lang.render(scene, rng=random.Random(seed)).split("\n>")[0]
                    for sentence in re.split(r"(?<=[.!?»”])\s+", story):
                        self.assertLessEqual(len(re.findall(so[code], sentence, re.I)), 1,
                                             f"{code}: {sentence}")

    def test_polish_sie_before_a_comma(self):
        pl = Language.load("pl")
        told = [pl.render(scene, rng=random.Random(seed))
                for scenes in self.scenes.values() for seed, scene in enumerate(scenes)]
        self.assertTrue(any(re.search(r"\bKiedy \w+ się zmęczył(a)?, ", t) for t in told))
        for text in told:
            self.assertNotRegex(text, r"\w się, ")


if __name__ == "__main__":
    unittest.main()
