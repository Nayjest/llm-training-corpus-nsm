"""python -m unittest nsm.test_motives

Why people do what they do (pack motives), and the text says it. A
neighbour's bag is carried for the promised apple or out of kindness,
and the apple ends with him or stays with her; a glass is broken and
lied about for fear of the blame, then owned up to for the shame or kept
silent; a promise to help is kept at the cost of a football game, or
broken for it. Each "why" is answered by the motive the text gave, and
each state at the end («ashamed», «knows the truth», «can rely on») is
«yes» as often as «no». A thing named in a question in quotes, or a
person the motive is about, is said in full, not as a pronoun.
"""

from __future__ import annotations

import random
import unittest

from nsm.core.realize import Language
from nsm.core.story import Ask, Library, generate

LANGS = tuple(Language.available())
SEEDS = 40
SCENARIOS = ("help_neighbour", "broken_glass", "kept_promise")


class Motives(unittest.TestCase):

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
        # a "why" of how one feels at the end, after «how does X feel»
        # (`story._questions`), asks no motive
        return [q for scene in self.scenes[name] for q in scene.questions if q.kind is kind
                and not (q.kind is Ask.WHY and q.about.pred.startswith("feel_"))]

    def ends(self, name, done, states):
        """Each scene's state at the end, asked either way: `done` said
        ends it. Both branches come, and «yes» answers both questions."""
        found = set()
        for scene in self.scenes[name]:
            holds = done not in [p.pred for p in scene.props]
            for q in scene.questions:
                if q.kind is Ask.YESNO and q.about.pred in states:
                    self.assertEqual(q.yes, (q.about.pred == states[0]) == holds, name)
                    found.add((q.about.pred, q.yes))
        self.assertEqual(found, {(s, yes) for s in states for yes in (True, False)}, name)

    def test_carried_for_the_apple_or_out_of_kindness(self):
        whys = self.asked("help_neighbour", Ask.WHY)
        self.assertGreater(len(whys), SEEDS * 3 // 4)   # questions are capped per scene
        self.assertEqual({(q.about.pred, q.cause.pred) for q in whys},
                         {("carry_for", "promise_reward"), ("carry_for", "see_struggle")})
        for scene in self.scenes["help_neighbour"]:
            preds = [p.pred for p in scene.props]
            promised = "promise_reward" in preds
            self.assertNotEqual(promised, "see_struggle" in preds)
            # the promised apple is given; the unpromised one is refused
            self.assertEqual("give" in preds, promised)
            self.assertEqual("refuse_reward" in preds, not promised)
            self.assertEqual("stay_with" in preds, not promised)
            helper = next(p for p in scene.props if p.pred == "carry_for").arg("agent")
            neighbour = scene.props[0].arg("agent")
            for q in scene.questions:
                if q.kind is Ask.WHERE:
                    self.assertEqual(q.entity, helper if promised else neighbour)
                if q.kind is Ask.WHO:
                    self.assertEqual(q.entity, neighbour if promised else helper)

    def test_a_lie_for_fear_and_the_truth_for_shame(self):
        whys = self.asked("broken_glass", Ask.WHY)
        self.assertGreater(len(whys), SEEDS * 3 // 4)   # questions are capped per scene
        self.assertEqual({(q.about.pred, q.cause.pred) for q in whys}, {("lie_blame", "fear_blame")})
        for scene in self.scenes["broken_glass"]:
            preds = [p.pred for p in scene.props]
            owned = "own_up" in preds
            self.assertNotEqual(owned, "keep_secret" in preds)
            self.assertEqual("praise_truth" in preds, owned)
            self.assertEqual("still_ashamed" in preds, not owned)
            # asked, afraid, so lied; believed, then ashamed
            order = ["break_by_accident", "ask_who_broke", "fear_blame", "lie_blame",
                     "believe_lie", "get_ashamed"]
            self.assertEqual([p for p in preds if p in order], order)
            self.assertEqual(next(p for p in scene.props if p.pred == "lie_blame").link, "so")
            own = next((p for p in scene.props if p.pred == "own_up"), None)
            if own:
                self.assertEqual((own.link, own.because), ("so", "get_ashamed"))
        # owned up: no longer ashamed, and the one lied to knows the truth
        self.ends("broken_glass", "praise_truth", ("be_ashamed", "not_ashamed"))
        self.ends("broken_glass", "own_up", ("not_know_truth", "know_truth"))

    def test_a_promise_kept_at_a_cost_or_broken_for_a_wish(self):
        whys = self.asked("kept_promise", Ask.WHY)
        self.assertGreater(len(whys), SEEDS * 3 // 4)   # questions are capped per scene
        self.assertEqual({(q.about.pred, q.cause.pred) for q in whys},
                         {("refuse_invite", "promise_help"), ("go_football", "want_go")})
        for scene in self.scenes["kept_promise"]:
            # «Оля жила по сусідству з Петром» may come too, or not
            preds = [p.pred for p in scene.props if p.pred != "live_next_door"]
            kept = "refuse_invite" in preds
            self.assertNotEqual(kept, "go_football" in preds)
            # the wish comes either way; the promise is said first
            self.assertEqual(preds[:3], ["promise_help", "invite_out", "want_go"])
            self.assertEqual("say_reliable" in preds, kept)
            self.assertEqual({"wait_in_vain", "feel_bad", "think_unreliable"} <= set(preds), not kept)
            # the one who invites is a third person
            invite = next(p for p in scene.props if p.pred == "invite_out")
            promise = next(p for p in scene.props if p.pred == "promise_help")
            self.assertEqual(invite.arg("addressee"), promise.arg("agent"))
            self.assertNotIn(invite.arg("agent"), (promise.arg("agent"), promise.arg("addressee")))
        for q in self.asked("kept_promise", Ask.WHO):
            self.assertEqual(q.about.pred, "invite_out")
        # kept: she can rely on him; broken: she thinks she cannot
        self.ends("kept_promise", "think_unreliable", ("rely_on", "not_rely_on"))

    def test_named_in_full_where_a_pronoun_would_mislead(self):
        wrong = {"uk": r"що (йому|їй) важко|Хто розбив (його|її)\?|що (він|вона) впа",
                 "pl": r"że (mu|jej) jest ciężko|Kto (go|ją) stłukł|że (on|ona) sam"
                       r"|(^|[.!?] )(Mu|Jej) (wciąż|było|zrobiło)",
                 "es": r"que (él|ella) (no podía|se había)|rompió (él|ella)\?",
                 "en": r"too heavy for (him|her)\b|Who broke it\?|that (he|she|it) had fallen",
                 "de": r"zu schwer für (ihn|sie)\b|Wer hat (es|ihn|sie) zerbrochen\?"
                       r"|dass (er|sie|es) (von selbst )?heruntergefallen",
                 "fr": r"trop lourd pour (lui|elle)\b|Qui l'a cassée? \?|qu'(il|elle) était tombée?\b"}
        for code in LANGS:
            for texts in self.told[code].values():
                for text in texts:
                    self.assertNotRegex(text, wrong[code], code)

    def test_the_one_who_waits_is_the_one_who_is_sad(self):
        # one subject: «Оля марно чекала Тараса весь день і сумувала»,
        # never «але він так і не прийшов, і засмутився»
        waited = {"uk": "марно", "pl": "na próżno", "es": "en vano", "en": "in vain", "de": "vergeblich",
                  "fr": "en vain"}
        for code in LANGS:
            for scene, text in zip(self.scenes["kept_promise"], self.told[code]["kept_promise"]):
                if "wait_in_vain" in [p.pred for p in scene.props]:
                    self.assertIn(waited[code], text, code)


if __name__ == "__main__":
    unittest.main()
