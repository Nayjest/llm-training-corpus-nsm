"""python -m unittest nsm.test_compose

How a story's sentences are put together (core/compose.py): each text
draws its rhythm, each junction its shape, from the language's data. A
cause goes after its effect only where it is that effect's cause, a
concession only where one of the two says what did not happen and the
second is about someone the first is about; a choice that does not come
out is taken back; nothing of it reaches a dictionary's example; and the
questions still ask what the text says.
"""

from __future__ import annotations

import random
import re
import unittest
from collections import Counter

from nsm.core import compose
from nsm.core.realize import SLOT, Language, _listed, _State
from nsm.core.story import Library, Prop, generate
from nsm.validate import early_pronouns

LANGS = tuple(Language.available())
SCENES = ("hide_find", "learn_alone", "give_up_learning", "rivalry", "feed_cat", "fear",
          "high_thing_alone", "friend_persuades")
SEEDS = 12


class Compose(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = Library.load()
        cls.langs = {code: Language.load(code) for code in LANGS}
        cls.scenes = [generate(cls.library, random.Random(seed), name)
                      for name in SCENES for seed in range(SEEDS)]

    def test_every_language_has_its_choices(self):
        """Each language says more connectives and a clause told first;
        all but the verb-second German and the passé-simple French put a
        time word after the subject."""
        for code, lang in self.langs.items():
            with self.subTest(lang=code):
                more = lang.compose["more"]
                self.assertTrue({"join_so", "join_because", "link_but"} <= set(more), code)
                self.assertTrue({"since", "since_state"} & set(more), code)
                self.assertTrue(lang.compose["reported"], code)
                if code not in ("de", "fr"):
                    self.assertTrue(lang.compose["after_subject"], code)

    def test_a_reported_variant_says_the_same_roles(self):
        """What someone said, reported, names the roles its quoted
        template names, so a question asks it of the same people."""
        for code, lang in self.langs.items():
            for pred, said in lang.compose["reported"].items():
                quoted = {name for t in _listed(lang.templates[pred])
                          for name, _, _ in SLOT.findall(t) if name not in ("V", "A")}
                for variant in _listed(said):
                    with self.subTest(lang=code, pred=pred):
                        names = {name for name, _, _ in SLOT.findall(variant) if name not in ("V", "A")}
                        self.assertLessEqual(names, quoted, variant)
                        self.assertIn("agent", names, variant)

    def test_a_cause_after_its_effect_is_its_cause(self):
        hide = Prop("hide", action="hide", moment=1)
        self.assertTrue(compose.caused(hide, Prop("cannot_see", link="so", moment=1)))
        self.assertFalse(compose.caused(hide, Prop("cannot_see", link="so", moment=2)))
        self.assertTrue(compose.caused(Prop("ask_for"), Prop("give", link="so", because="ask_for")))
        self.assertFalse(compose.caused(Prop("ask_for"), Prop("give", link="so", because="accept")))
        self.assertFalse(compose.caused(hide, Prop("cannot_see", link="but", moment=1)))

    def test_a_concession_concedes(self):
        """«Хоча він шукав її, він не знайшов її», «Хоча Ліза попросила
        в неї яблуко, Мелісса не дала їй його», but no «Хоча мама була
        близько, Борис не міг дістати їжі»."""
        self.assertTrue(compose.concedes("look_spot", {"a", "b"}, Prop("not_find", link="but"), "a"))
        self.assertTrue(compose.concedes("ask_for", {"a", "b"}, Prop("not_give", link="but"), "b"))
        self.assertFalse(compose.concedes("be_near", {"m"}, Prop("cannot_take", link="but"), "b"))
        self.assertFalse(compose.concedes("want_thing", {"a"}, Prop("see_rain", link="but"), "a"))
        self.assertFalse(compose.concedes("look_spot", {"a"}, Prop("not_find", link="so"), "a"))

    def test_the_texts_draw_every_rhythm(self):
        """Short plain sentences in one text, long joined ones in another:
        the longest sentence of a text takes every length a style allows."""
        longest = Counter()
        for scene in self.scenes:
            text = self.langs["uk"].render(scene, with_questions=False, rng=random.Random(7))
            longest[max(len(s.split()) for s in re.split(r"(?<=[.!?»])\s+", text))] += 1
        self.assertGreater(len(longest), 8, longest)

    def test_choices_are_made_in_every_language(self):
        """Each language tells some pair in another order: a clause first
        («Хоча…», «Since…», «Aunque…»), or a cause after its effect."""
        for code, lang in self.langs.items():
            with self.subTest(lang=code):
                said = " ".join(lang.render(scene, with_questions=False, rng=random.Random(i))
                                for i, scene in enumerate(self.scenes))
                firsts = {re.escape(re.split(r"\s*[⇄⇥]?\{", t)[0].capitalize())
                          for key in ("since", "since_state", "although")
                          for t in _listed(lang.compose["more"].get(key, []))}
                self.assertRegex(said, "|".join(firsts), code)

    def test_a_choice_taken_back_leaves_no_trace(self):
        """A telling that did not come out is undone: the state is as it
        was, so the plain telling after it is the one it would have been."""
        lang = self.langs["en"]
        scene = self.scenes[0]
        state = _State(rng=random.Random(3), rich=True, composed=True)
        lang.narrate(scene.props[:2], state)
        saved = state.snapshot()
        before = (dict(state.mentions), state.sentence, state.line, state.rng.random())
        state.restore(saved)
        lang.narrate(scene.props[2:], state)
        state.restore(saved)
        self.assertEqual((dict(state.mentions), state.sentence, state.line, state.rng.random()), before)
        state.restore(saved)
        lang.narrate(scene.props[2:], state)
        state.restore(saved)
        self.assertEqual((dict(state.mentions), state.sentence, state.line, state.rng.random()), before)

    def test_no_choice_in_a_dictionary_example(self):
        """A telling that is not composed (a dictionary's example) says
        none of the further connectives and no clause told first."""
        lang = self.langs["uk"]
        more = {t.split(" {")[0].strip(" ,").lower() for key, found in lang.compose["more"].items()
                if key not in ("when", "join_and") for t in _listed(found)}
        for i, scene in enumerate(self.scenes):
            state = _State(rng=random.Random(i))
            text = " ".join(lang.narrate(scene.props, state)).lower()
            for word in more - {"після того як", "щойно", "як тільки"}:
                self.assertNotRegex(text, rf"(?<!\w){re.escape(word)}(?!\w)", text)

    def test_the_questions_ask_what_the_text_says(self):
        """However a pair is told, «чому» is answered by its cause, said as
        the text said it."""
        lang = self.langs["uk"]
        for i, scene in enumerate(self.scenes):
            out = lang.render(scene, rng=random.Random(i))
            text, *pairs = out.split("\n> ")
            for pair in pairs:
                question, answer = pair.split("\n< ")[:2]
                if answer.startswith("Бо ") and "«" not in answer:
                    words = set(answer.lower().strip(".").split()[1:])
                    self.assertTrue(words & set(text.lower().replace(",", " ").split()), out)

    def test_a_thing_named_may_be_its_pronoun(self):
        """«Il y avait une flaque. Elle gela…» names the puddle before
        its pronoun; a person's pronoun before the name is still wrong."""
        fr = self.langs["fr"]
        scene = generate(self.library, random.Random(0), "puddle_freezes")
        self.assertEqual(early_pronouns(fr, scene, "Près de la maison, il y avait une flaque. "
                                                   "Elle gela, parce que la nuit, il fit très froid."), [])
        self.assertTrue(early_pronouns(fr, scene, "Près de la maison, il y avait une flaque. "
                                                  "Il vit de la glace sur la flaque."))


if __name__ == "__main__":
    unittest.main()
