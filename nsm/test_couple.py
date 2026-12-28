"""python -m unittest nsm.test_couple

Two grown-ups (pack couple). A «yes» to a date or a kiss is why it
happens; a «no» is why it does not, and the text says the rule the one
who asked knows: «no» means «no». A quarrel ends
because one forgave, and the anger is gone, or the sorry is not
forgiven yet; jealousy comes from what one saw and goes when one
believes, or stays; a family begins with a birth, or the story ends
while she is pregnant — so each state at the end is «yes» as often as
«no». A couple
is a man and a woman, and either may ask. Pronouns after a preposition
take their own forms: «з нею», «z nią», and a Spanish person as an
object is a clitic or «a» and the name: «la besó», «besó a Marta».
"""

from __future__ import annotations

import random
import re
import unittest

from nsm.core.realize import Language
from nsm.core.story import Ask, Library, generate

LANGS = tuple(Language.available())
SEEDS = 40
SCENARIOS = ("ask_out", "may_kiss", "quarrel_make_up", "jealous_trust", "family_formed")


def people(scene):
    """Each person in the scene by key, with their name index."""
    return {e.key: e for p in scene.props for e in p.args.values()
            if getattr(e, "name_index", None) is not None and not e.object}


class Couple(unittest.TestCase):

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

    def test_a_yes_is_why_and_a_no_is_why_not(self):
        for name, yes, done, no, not_done in (
                ("ask_out", "date_yes", "go_date", "date_no", "not_insist"),
                ("may_kiss", "kiss_yes", "kiss", "kiss_no", "not_kiss")):
            branches = set()
            for scene in self.scenes[name]:
                preds = [p.pred for p in scene.props]
                said_yes = yes in preds
                branches.add(said_yes)
                self.assertEqual(done in preds, said_yes, name)
                self.assertEqual(not_done in preds, not said_yes, name)
                # the one who heard «no» knows what it means: said after
                self.assertEqual("rule_no" in preds, not said_yes, name)
            self.assertEqual(branches, {True, False}, name)
            causes = {(q.about.pred, q.cause.pred) for q in self.asked(name, Ask.WHY)}
            self.assertEqual(causes, {(done, yes), (not_done, no)}, name)

    def test_a_quarrel_ends_when_one_forgives(self):
        whys = self.asked("quarrel_make_up", Ask.WHY)
        self.assertEqual({(q.about.pred, q.cause.pred) for q in whys},
                         {("make_up", "forgive"), ("get_angry", "come_late")})
        # forgiven: no longer angry; not forgiven: angry still, and said so
        self.ends("quarrel_make_up", "forgive", ("be_angry_at", "not_angry_at"))
        for scene in self.scenes["quarrel_make_up"]:
            preds = [p.pred for p in scene.props]
            forgiven = "forgive" in preds
            self.assertEqual("make_up" in preds, forgiven)
            self.assertEqual("still_angry" in preds, not forgiven)
            self.assertLess(preds.index("quarrel"), preds.index("say_sorry"))
            if forgiven:
                self.assertLess(preds.index("make_up"), preds.index("hug"))
            else:
                self.assertLess(preds.index("not_forgive"), preds.index("still_angry"))

    def test_jealousy_comes_from_what_one_saw_and_goes(self):
        whys = self.asked("jealous_trust", Ask.WHY)
        self.assertEqual({(q.about.pred, q.cause.pred) for q in whys},
                         {("get_jealous", "see_talk"), ("trust_again", "tell_colleague")})
        # believed: no longer jealous; not believed: jealous still
        self.ends("jealous_trust", "trust_again", ("be_jealous", "not_jealous"))
        for scene in self.scenes["jealous_trust"]:
            preds = [p.pred for p in scene.props]
            self.assertEqual("stop_jealous" in preds, "trust_again" in preds)
            self.assertEqual("still_jealous" in preds, "not_believe" in preds)
            self.assertNotEqual("trust_again" in preds, "not_believe" in preds)

    def test_a_family_begins_with_a_birth(self):
        born = [scene for scene in self.scenes["family_formed"]
                if "give_birth" in [p.pred for p in scene.props]]
        self.assertTrue(0 < len(born) < SEEDS)
        whys = self.asked("family_formed", Ask.WHY)
        self.assertEqual(len(whys), len(born))
        self.assertEqual({(q.about.pred, q.cause.pred) for q in whys},
                         {("become_parents", "give_birth")})
        for scene in self.scenes["family_formed"]:
            preds = [p.pred for p in scene.props]
            self.assertLess(preds.index("marry"), preds.index("get_pregnant"))
            if scene in born:
                self.assertLess(preds.index("get_pregnant"), preds.index("give_birth"))
        # born: no longer pregnant; not yet: pregnant
        self.ends("family_formed", "give_birth", ("be_pregnant", "not_pregnant"))

    def test_a_couple_is_a_man_and_a_woman(self):
        # names: an even index is a man, an odd one a woman, in every language
        for name, scenes in self.scenes.items():
            first = set()
            for scene in scenes:
                couple = [e for e in scene.props[0].args.values() if e.key in people(scene)]
                self.assertEqual(len(couple), 2, name)
                self.assertEqual({e.name_index % 2 for e in couple}, {0, 1}, name)
                first.add(couple[0].name_index % 2)
            # either may ask, sees, comes late; a family: he loves her first
            self.assertEqual(first, {0} if name == "family_formed" else {0, 1}, name)
        for scene in self.scenes["family_formed"]:
            mother = next(p for p in scene.props if p.pred == "get_pregnant").args["agent"]
            self.assertEqual(mother.name_index % 2, 1)
        for scene in self.scenes["jealous_trust"]:
            seen = next(p for p in scene.props if p.pred == "see_talk")
            self.assertNotEqual(seen.args["other"].name_index % 2,
                                seen.args["third"].name_index % 2)

    def test_pronouns_after_a_preposition(self):
        wrong = {"uk": r"\b(з|із|зі|на) (його|її)\b",
                 "pl": r"\b(z|ze|do) (go|ją|jej)\b|\b(jej|go|ją) (do|z)\.",
                 # «y Marta a él» is how Spanish says «and Marta loved him»
                 "es": r"\b(besar|besó|avisó|perdonó|vio|creyó|abrazó|invitar) a (él|ella)\b",
                 # a question «Why did he did not …»; a question may lead in with «Do you know»
                 "en": r"(?m)^> [^\n]*\bdid\b[^\n]*\bdid not\b",
                 "de": r"\b(mit|zu|von|bei) (er|ihn|sie)\b",
                 "fr": r"\b(embrassa|crut|vit|invita|serra) (lui|elle)\b"}
        right = {"uk": r"\bз (ним|нею)\b", "pl": r"\bz (nim|nią)\b",
                 "es": r"\b(la|lo) (besó|abrazó|perdonó)\b", "en": r"\bwith (him|her)\b",
                 "de": r"\bmit (ihm|ihr)\b", "fr": r"\bl'(embrassa|invita)\b|\b(le|la) crut\b"}
        for code in LANGS:
            told = [t for texts in self.told[code].values() for t in texts]
            for text in told:
                self.assertNotRegex(text, wrong[code], code)
            self.assertTrue(any(re.search(right[code], t) for t in told), code)

    def test_the_rule_is_a_sentence_of_its_own(self):
        opens = {"en": "After all, ", "es": "Al fin y al cabo, ", "pl": "Przecież ", "uk": "Адже ",
                 "de": "Schließlich ", "fr": "Après tout, "}
        for code in LANGS:
            for name in ("ask_out", "may_kiss"):
                for scene, text in zip(self.scenes[name], self.told[code][name]):
                    if "rule_no" in [p.pred for p in scene.props]:
                        self.assertRegex(text, rf"[.!?»”] {opens[code]}", f"{code}: {text}")


if __name__ == "__main__":
    unittest.main()
