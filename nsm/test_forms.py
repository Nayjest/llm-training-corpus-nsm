"""python -m unittest nsm.test_forms

A presentation form lays out what the plain text says and adds nothing:
the same story, the same questions and answers. A title names what the
scene is about; a question asked first is answered right after the
text; a list tells one step a line, in the order it happened; a table
says who has what or what lies where at first, and the text the rest.
A retelling says the story again in one sentence after it; a dialogue
is the story as its two people say it, with the questions those lines
answer. The form is the scene's own draw, so it never moves the scenes
that follow, and the checks read every form back.
"""

from __future__ import annotations

import random
import re
import unittest
from unittest import mock

from nsm import validate
from nsm.core import forms, names
from nsm.core.realize import Language, capitalized, steps
from nsm.core.story import Ask, Library, follows, generate, seeded
from nsm.guess import Masks, patterns


class Forms(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.library = Library.load()
        cls.en = Language.load("en")
        cls.uk = Language.load("uk")

    def scene(self, name: str, seed: int = 0):
        return generate(self.library, random.Random(seed), name)

    def test_openings_cover_prefixes_before_the_question_word(self):
        # "Who ..." and "So who ..." share a question word. Only look
        # before the first slot, so "{clause}. Why?" is not an opening.
        def words(template):
            return re.findall(r"\w+", template.partition("{")[0].casefold())

        for code in Language.available():
            lang = Language.load(code)
            openings = tuple(p + " " for p in lang.ask.get("openings", ()))
            for key in ("who", "why", "where", "what", "feel", "how_many"):
                direct, *variants = forms.listed(lang.questions[key])
                self.assertFalse(direct.startswith(openings), (code, direct))
                head = words(direct)
                if not head:  # the question word itself can be inflected in a slot
                    continue
                for variant in variants:
                    prefix = words(variant)
                    if head[0] in prefix and prefix[0] != head[0]:
                        self.assertTrue(variant.startswith(openings), (code, variant))

    def test_only_a_repeated_opening_takes_the_direct_wording(self):
        questions = [q for i in range(12) for q in self.scene("moved_while_away", i).questions
                     if not q.bare and q.kind in (Ask.WHY, Ask.WHO, Ask.FEEL)]
        for code in Language.available():
            lang = Language.load(code)
            openings = tuple(p + " " for p in lang.ask.get("openings", ()))
            if not openings:
                continue
            q = next(q for q in questions if lang.question(q)[0].startswith(openings))
            usual = lang.question(q)
            direct = lang.first_wordings().question(q)
            self.assertFalse(direct[0].startswith(openings), (code, direct))
            self.assertEqual(usual[1], direct[1])
            # The third follows a direct question. The next record
            # also starts fresh, even on the same cached language.
            self.assertEqual(lang.question_pairs([q, q, q], {}, "", {}),
                             [usual, direct, usual])
            self.assertEqual(lang.question_pairs([q], {}, "", {}), [usual])

    def test_the_slots_names_give_the_text_written_before(self):
        """Read with the slots' own names, a marked story is the story the
        realizer writes with them: a marker is a name to it. About one in
        a hundred may join a sentence the other way, where a name begins
        like a word near it («William … will»), or where a name too short
        to count as a repeated word is said twice («Ana …, y Ana», which
        its marker does not join). Every scenario: in a third of them one
        in a hundred is one story, and which third shifts with each
        scenario added and each choice a telling draws (core/compose.py),
        so the bound leaves room for one in seventy."""
        for code in Language.available():
            lang = Language.load(code)
            marked, differ, n = names.marked(lang), 0, 0
            kinds = [k for k, s in self.library.scenarios.items()
                     if lang.supports(s, self.library.actions)]
            for kind in kinds:
                for i in range(3):
                    scene = generate(self.library, seeded(5, kind, i), kind)
                    old = forms.render(lang, scene, seeded(5, kind, i, "told"))
                    new = names.plain(lang, forms.render(marked, scene, seeded(5, kind, i, "told")))
                    differ += old != new
                    n += 1
            self.assertLessEqual(differ, n // 70, code)

    def test_every_form_says_the_plain_text(self):
        for name in ("false_belief", "share", "see_doctor", "guest", "feed_cat",
                     "morning_told_back", "get_it", "room", "swap_colors", "compare"):
            for lang in (self.en, self.uk):
                with self.subTest(name=name, lang=lang.code):
                    self.assertEqual(validate.layouts(lang, self.scene(name)), [])

    def test_question_first_is_answered_after_the_text(self):
        scene = self.scene("false_belief")
        text = self.en.render(scene)
        out = forms.lay(self.en, scene, text, "asked_first")
        first, story, answer = out.split("\n")[:3]
        self.assertTrue(first.startswith("> "))
        self.assertTrue(any(first.endswith(f) for f in forms.listed(self.en.forms["asked_first"])))
        self.assertEqual(story, text.split("\n")[0])
        self.assertTrue(answer.startswith("< "))
        self.assertEqual(len(forms.pairs(out)), len(forms.pairs(text)))

    def test_title_names_the_thing_or_the_people(self):
        nom = lambda e: self.en.noun(e, "nom", known=True)
        for seed in range(8):
            scene = self.scene("false_belief", seed)
            people, things = forms._central(scene)
            first = forms._first_said(scene)
            a, b = sorted(people[:2], key=first)
            options = {capitalized(f"{nom(a)} and {nom(b)}")}
            if things:
                options |= {capitalized(nom(things[0])),
                            capitalized(f"{nom(people[0])} and {nom(things[0])}")}
            with self.subTest(seed=seed):
                self.assertIn(forms.title(self.en, scene), options)

    def test_no_title_from_a_kind_or_a_count(self):
        for name in ("ask_by_kind", "eat_some", "pick_trait"):
            for seed in range(6):
                scene = self.scene(name, seed)
                things = forms._central(scene)[1]
                renamed = {e.key for p in scene.props for e in p.args.values()
                           if e.object in self.library.kinds}
                with self.subTest(name=name, seed=seed):
                    self.assertFalse({e.key for e in things} & renamed)
                    self.assertFalse([e for e in things if e.alike])

    def test_a_title_body_is_the_story(self):
        scene = self.scene("guest")
        text = self.uk.render(scene)
        out = forms.lay(self.uk, scene, text, "titled")
        self.assertEqual(forms.body(out), [text.split("\n")[0]])
        self.assertEqual(out.split("\n")[0], forms.title(self.uk, scene))

    def test_form_is_the_scene_own(self):
        """Laying a scene out draws nothing from the shared stream, and
        the same scene is laid out the same way."""
        a, b = random.Random(7), random.Random(7)
        one = generate(self.library, a, "false_belief")
        forms.render(self.en, one, random.Random(1))
        again = generate(self.library, b, "false_belief")
        self.assertEqual(repr(generate(self.library, a, "share").props),
                         repr(generate(self.library, b, "share").props))
        self.assertEqual(forms.layout(one), forms.layout(again))
        self.assertEqual(forms.title(self.en, one), forms.title(self.en, again))

    def test_layouts_catches_a_strange_title(self):
        scene = self.scene("false_belief")
        with mock.patch.object(forms, "title", return_value="The dragon"):
            found = validate.layouts(self.en, scene)
        self.assertTrue(any("dragon" in f for f in found), found)

    def test_guess_reads_a_question_asked_first(self):
        frame = forms.listed(self.en.forms["asked_first"])[0]
        text = f"> Who took the ball? {frame}\nJohn had a ball. Mary took it.\n< Mary."
        found = patterns([{"type": "story", "split": "train", "text": text}],
                         Masks.of(self.en), {"story"})
        self.assertEqual(dict(found[("other", "Who took the X?")]), {"P2.": 1})

    def test_a_list_tells_what_happened_in_time_order(self):
        """«Before that he had gotten dressed» becomes its own line, in
        its place: the list's order is the order of what happened."""
        scene = self.scene("morning_told_back")
        # «Before that», «Earlier»: the language's words for it
        before = [t.split(" {")[0].capitalize() for t in (
            forms.listed(self.en.templates["link_before"])
            + forms.listed(self.en.compose["more"].get("link_before", [])))]
        told = self.en.render(scene, with_questions=False)
        self.assertTrue(any(word in told for word in before), told)
        out = self.en.render(scene, listed=True)
        lines = forms.body(out)
        self.assertEqual([line.split(". ", 1)[0] for line in lines],
                         [str(i) for i in range(1, len(lines) + 1)])
        self.assertFalse(any(word in out for word in before), out)
        self.assertNotIn(" had ", out.split("\n>")[0])
        self.assertEqual(lines[2], f"3. {lines[2][3:].split()[0]} got dressed.")
        self.assertEqual(len(forms.pairs(out)), len(forms.pairs(self.en.render(scene))))

    def test_next_is_the_next_line(self):
        """«What happened after that» is answered by the line after the
        one it asks about: what comes of an event stays on its line."""
        asked = 0
        for name in ("false_belief", "heard_lie", "box_moved", "get_it", "morning_told_back"):
            for seed in range(10):
                scene = self.scene(name, seed)
                _, lines = steps(scene.props)
                where = {id(p): i for i, line in enumerate(lines) for p in line}
                for q in scene.questions:
                    if q.kind is Ask.NEXT:
                        asked += 1
                        self.assertEqual(where[id(q.other)], where[id(q.about)] + 1, name)
        self.assertGreater(asked, 5)

    def test_layouts_catches_a_broken_list(self):
        scene = next(s for s in (self.scene("false_belief", seed) for seed in range(20))
                     if "\n< No." in self.en.render(s))
        render = Language.render

        def broken(lang, scene, *args, listed=False, **kwargs):
            out = render(lang, scene, *args, listed=listed, **kwargs)
            return out.replace("\n2. ", "\n3. ").replace("\n< No.", "\n< Yes.") if listed else out

        with mock.patch.object(Language, "render", autospec=True, side_effect=broken):
            found = validate.layouts(self.en, scene)
        self.assertTrue(any(f.startswith("listed: numbered") for f in found), found)
        self.assertTrue(any(f.startswith("listed: other answers") for f in found), found)

    def test_a_list_needs_two_steps(self):
        self.assertFalse(forms.listable(self.scene("room")))
        self.assertTrue(forms.listable(self.scene("get_it")))
        with mock.patch.object(forms, "layout", return_value="listed"):
            self.assertNotIn("\n1. ", forms.render(self.uk, self.scene("room")))
            self.assertIn("\n1. ", forms.render(self.uk, self.scene("get_it")))

    def test_which_opening_a_table_says(self):
        kinds = {name: forms.tabled(self.scene(name))[0]
                 for name in ("compare", "swap_colors", "room", "box_moved", "two_into_one",
                              "get_it")}
        self.assertEqual(kinds, {"compare": "has", "swap_colors": "has", "room": "where",
                                 "box_moved": "", "two_into_one": "", "get_it": ""})

    def test_a_table_says_the_opening_and_the_text_the_rest(self):
        scene = self.scene("swap_colors")
        _, facts = forms.tabled(scene)
        out = forms.table(self.en, scene)
        lines = out.split("\n")
        self.assertEqual(lines[:3], ["At the beginning:", "| Who | What |", "|---|---|"])
        self.assertEqual(len(lines[3:3 + len(facts)]), 2)
        for fact, line in zip(facts, lines[3:]):
            self.assertEqual(line, f"| {self.en.noun(fact.args['holder'], 'nom')} | "
                                   f"{capitalized(self.en.noun(fact.args['theme'], 'nom', bare=True))} |")
        prose = lines[3 + len(facts)]
        self.assertFalse(prose.startswith(">"))
        self.assertNotIn(" had a ", prose)                      # the table said it
        self.assertIn(prose.split()[0], {self.en.noun(f.args["holder"], "nom") for f in facts})
        self.assertEqual(len(forms.pairs(out)), len(forms.pairs(self.en.render(scene))))

    def test_a_table_is_drawn_for_some_scenes_it_fits(self):
        leads = [forms.render(self.uk, self.scene("compare", seed)).startswith("На початку:")
                 for seed in range(60)]
        self.assertTrue(5 < sum(leads) < 35, sum(leads))
        self.assertFalse(any(forms.render(self.uk, self.scene("get_it", seed)).startswith(
            "На початку:") for seed in range(30)))

    def test_layouts_catches_a_strange_cell(self):
        scene = self.scene("room")
        with mock.patch.object(forms, "row", return_value=["Dragon", "On the moon"]):
            found = validate.layouts(self.en, scene)
        self.assertTrue(any(f.startswith("table: cells say") for f in found), found)

    def test_layout_weights(self):
        drawn = {forms.layout(self.scene(name, seed)) for name in ("share", "false_belief")
                 for seed in range(40)}
        self.assertEqual(drawn, set(forms.LAYOUTS))


class Retold(unittest.TestCase):
    """A summary and a dialogue: the story's main events said again, in
    one sentence after the text or in its people's own words."""

    @classmethod
    def setUpClass(cls):
        cls.library = Library.load()
        cls.langs = {code: Language.load(code) for code in tuple(Language.available())}

    def scene(self, name: str, seed: int = 0):
        return generate(self.library, random.Random(seed), name)

    def test_a_summary_retells_in_one_sentence_after_the_text(self):
        uk = self.langs["uk"]
        scene = self.scene("hide_find")
        text = uk.render(scene)
        out = forms.lay(uk, scene, text, "summary")
        lines = out.split("\n")
        self.assertEqual(lines[0], text.split("\n")[0])
        self.assertIn(lines[1][2:], forms.listed(uk.forms["summary"]["ask"]))
        self.assertEqual(lines[2], "< Віктор сховав яблуко, а Михайло довго шукав його "
                                   "й нарешті знайшов.")
        self.assertEqual(forms.pairs(out)[1:], forms.pairs(text))
        self.assertEqual(validate.summary_layout(uk, scene, text), [])

    def test_departures_do_not_repeat_the_name(self):
        for name in ("took_one_of_two", "moved_one_of_two"):
            for i in range(32):
                scene = self.scene(name, i)
                for code in ("es", "pl"):
                    story = self.langs[code].render(scene, with_questions=False, rng=random.Random(i))
                    starts = [s.split()[0] for s in story.split(". ")]
                    self.assertFalse(any(a == b for a, b in zip(starts, starts[1:])), story)

    def test_location_adverbs_are_not_mentions_of_the_house(self):
        scene = self.scene("took_one_of_two")
        for code, text in [("uk", "Ключ там, і квітка там."),
                           ("en", "The key is there and the flower is there."),
                           ("es", "La llave está allí y la flor está allí."),
                           ("de", "Der Schlüssel ist dort und die Blume ist dort.")]:
            self.assertEqual(forms.twice(self.langs[code], scene.props, text), [])

    def test_articles_are_not_mentions_of_the_furniture(self):
        scenes = (self.scene("moved_one_of_two", i) for i in range(100))
        scene = next(s for s in scenes if any(e.object == "bed" for p in s.props
                                              for e in p.args.values()))
        for code, text, repeated, noun in [
                ("en", "The key is in the bag.", "The bed is by the bed.", "bed"),
                ("es", "La llave está en la caja.", "La cama junto a la cama.", "cama")]:
            self.assertEqual(forms.twice(self.langs[code], scene.props, text), [])
            self.assertEqual(forms.twice(self.langs[code], scene.props, repeated), [noun])

    def test_a_summary_in_every_language(self):
        for code, lang in self.langs.items():
            retold = forms.summary(lang, self.scene("hide_find"))
            with self.subTest(lang=code):
                self.assertTrue(retold.endswith("."), retold)
                self.assertNotRegex(retold[:-1], r"[.!?] ")
                self.assertIn(lang.forms["summary"]["join"].split("{")[0], retold)

    def test_a_summary_says_a_step_as_the_story_did(self):
        """«Софію звільнили» in the story is not «Софію покарали: її
        звільнили» in its retelling, and the other way round."""
        uk = self.langs["uk"]
        scene = self.scene("friend_stole", 2)
        stories = [uk.render(scene, rng=random.Random(r)).split("\n")[0] for r in range(8)]
        self.assertEqual({"покарали" in story for story in stories}, {True, False})
        for story in stories:
            with self.subTest(story=story):
                self.assertEqual("покарали" in forms.summary(uk, scene, story), "покарали" in story)

    def test_no_summary_of_a_short_story(self):
        """Two steps leave nothing to leave out: «Перекажи» asks for less
        than the story says."""
        for name in ("room", "guest"):
            for seed in range(6):
                scene = self.scene(name, seed)
                with self.subTest(name=name, seed=seed):
                    if len(steps(scene.props)[1]) < forms.RETOLD_STEPS:
                        self.assertEqual(forms.summary(self.langs["en"], scene), "")

    def test_twice_finds_a_thing_named_again(self):
        en = self.langs["en"]
        scene = self.scene("hide_find")
        thing = forms._central(scene)[1][0]
        noun = en.noun(thing, "nom", bare=True)
        self.assertEqual(forms.twice(en, scene.props, f"Matthew hid the {noun}, and Henry "
                                                      f"found the {noun}."), [noun])
        self.assertEqual(forms.twice(en, scene.props, f"Matthew hid the {noun}, and Henry "
                                                      "found it."), [])

    def test_a_dialogue_is_said_by_its_people(self):
        uk = self.langs["uk"]
        out = forms.dialogue(uk, self.scene("hide_find"))
        self.assertEqual(out.split("\n")[:3], ["— Вікторе, я довго шукав яблуко!",
                                                "— Михайле, я сховав його.",
                                                "— А я нарешті знайшов його!"])
        # the question in whichever wording the grammar draws for it
        self.assertRegex(out, r"> [^\n]*[Хх]то (?:ж )?сховав яблуко[?.]\n< Віктор\.")
        self.assertEqual(validate.dialogue_layout(uk, self.scene("hide_find"),
                                                  uk.render(self.scene("hide_find"))), [])

    def test_a_dialogue_speaks_in_the_first_person(self):
        """Spanish and Polish say «I» in the verb: «la escondí», «schowałem»."""
        said = {code: forms.dialogue(lang, self.scene("hide_find")).split("\n")[1]
                for code, lang in self.langs.items()}
        self.assertEqual(said, {"uk": "— Михайле, я сховав його.", "en": "“Henry, I hid it.”",
                                "es": "—Gonzalo, la escondí.", "pl": "– Wiktorze, schowałem je.",
                                "de": "„Felix, ich habe ihn versteckt.“",
                                "fr": "— Denis, je l'ai cachée."})

    def test_only_a_search_is_said_as_a_dialogue(self):
        en = self.langs["en"]
        for name in ("give_eat", "quarrel_make_up", "birthday"):
            for seed in range(6):
                with self.subTest(name=name, seed=seed):
                    self.assertEqual(forms.dialogue(en, self.scene(name, seed)), "")

    def test_retold_only_from_plain_scenes(self):
        """A titled or listed scene keeps its form: a new form takes its
        scenes from the plain ones only."""
        en = self.langs["en"]
        drawn = set()
        for seed in range(40):
            scene = self.scene("hide_find", seed)
            form = forms.retelling(en, scene)
            drawn.add(form)
            if form:
                self.assertEqual(forms.layout(scene), "plain")
                self.assertEqual(forms.ids(en, scene), {f"form:{form}"})
        self.assertLessEqual({"", "summary", "dialogue"}, drawn)
        self.assertLessEqual(drawn, {"", "summary", "dialogue", "told"})
        with mock.patch.object(forms, "layout", return_value="titled"):
            self.assertFalse(any(forms.retelling(en, self.scene("hide_find", seed))
                                 for seed in range(40)))

    def test_retelling_is_the_scene_own(self):
        a, b = random.Random(11), random.Random(11)
        one = generate(self.library, a, "hide_find")
        out = forms.render(self.langs["uk"], one, random.Random(1))
        again = generate(self.library, b, "hide_find")
        self.assertEqual(forms.retelling(self.langs["uk"], one), "dialogue")
        self.assertEqual(out, forms.render(self.langs["uk"], again, random.Random(2)))
        self.assertEqual(repr(generate(self.library, a, "share").props),
                         repr(generate(self.library, b, "share").props))

    def test_a_story_told_as_the_answer_to_a_request(self):
        uk = self.langs["uk"]
        told = [s for s in (self.scene("feed_cat", seed) for seed in range(80))
                if forms.retelling(uk, s) == "told"]
        self.assertTrue(told)
        for scene in told:
            plain = uk.render(scene, rng=random.Random(1))
            out = forms.render(uk, scene, random.Random(1))
            lines = out.split("\n")
            self.assertTrue(lines[0].startswith(("> Розкажи", "> Напиши")), out)
            self.assertEqual(lines[1], "< " + plain.split("\n")[0])
            self.assertEqual(forms.body(out), [plain.split("\n")[0]])
            self.assertEqual(forms.pairs(out), forms.pairs(plain))
            self.assertEqual(forms.ids(uk, scene), {"form:told"})
        # a cat's story is asked for as one about the cat, now and then
        self.assertTrue(any("про кота" in forms.request(uk, s) for s in told))

    def test_a_bare_follow_up_stays_after_its_question(self):
        uk = self.langs["uk"]
        fixed, where = uk.bare_lines()
        scenes = [s for s in (self.scene(name, seed) for name in ("asked_twice", "get_it", "lying",
                                                                  "did_not_hear", "tidy_up")
                              for seed in range(30)) if any(q.bare for q in s.questions)]
        self.assertTrue(scenes)
        self.assertGreater(len({q.kind for s in scenes for q in s.questions if q.bare}), 1)
        for scene in scenes:
            for before, q in zip([None, *scene.questions], scene.questions):
                if q.bare:
                    self.assertTrue(follows(before, q), (q.kind, before and before.kind))
            for form in forms.LAYOUTS:
                out = forms.lay(uk, scene, uk.render(scene), form)
                first = out.split("\n")[0]
                self.assertFalse(first in fixed or where.fullmatch(first), out)
                self.assertTrue(validate._bare_follows(uk, out), out)

    def test_layouts_catches_a_strange_request(self):
        uk = self.langs["uk"]
        scene = next(s for s in (self.scene("feed_cat", seed) for seed in range(80))
                     if forms.retelling(uk, s) == "told")
        with mock.patch.object(forms, "request", return_value="Розкажи історію про слона."):
            found = validate.layouts(uk, scene)
        self.assertTrue(any(f.startswith("told:") for f in found), found)

    def test_layouts_catches_a_strange_summary(self):
        en = self.langs["en"]
        scene = self.scene("hide_find", 3)
        self.assertEqual(forms.retelling(en, scene), "summary")
        with mock.patch.object(forms, "summary", return_value="The dragon ate the moon."):
            found = validate.layouts(en, scene)
        self.assertTrue(any(f.startswith("summary:") and "dragon" in f for f in found), found)

    def test_layouts_catches_a_strange_dialogue(self):
        en = self.langs["en"]
        scene = self.scene("hide_find", 11)
        self.assertEqual(forms.retelling(en, scene), "dialogue")
        dialogue = forms.dialogue

        def broken(lang, scene):
            first, *rest = dialogue(lang, scene).split("\n")
            return "\n".join([first.replace(", I ", ", he ", 1), *rest])

        with mock.patch.object(forms, "dialogue", side_effect=broken):
            found = validate.layouts(en, scene)
        self.assertTrue(any(f.startswith("dialogue:") for f in found), found)


class Devices(unittest.TestCase):
    """Language devices (`devices` in grammar.yaml): a long act said twice
    for emphasis, a question the story asks itself after a search that
    failed, a fact said short after its opposite. Each says what the
    plain words say; the questions keep the plain words."""

    @classmethod
    def setUpClass(cls):
        cls.library = Library.load()
        cls.en = Language.load("en")
        cls.uk = Language.load("uk")

    def texts(self, lang, name, seeds=range(24)):
        for seed in seeds:
            scene = generate(self.library, random.Random(seed), name)
            yield lang.render(scene, rng=random.Random(seed))

    def test_said_twice_now_and_then_asked_plainly(self):
        stories = [t.split("\n")[0] for t in self.texts(self.en, "asked_twice")]
        self.assertTrue(any("thought and thought" in s for s in stories))
        self.assertTrue(any("thought for a long time" in s for s in stories))
        for text in self.texts(self.en, "asked_twice"):
            self.assertNotIn("thought and thought", "\n".join(text.split("\n")[1:]))

    def test_asks_itself_once_then_names_who(self):
        asked = 0
        for text in self.texts(self.uk, "heard_lie"):
            story = text.split("\n")[0]
            self.assertLessEqual(story.count("Де ж"), 1)
            if "Де ж" in story:
                asked += 1
                after = story.split("?", 1)[1].split()
                self.assertNotIn(after[0], {"Він", "Вона", "Вони"}, story)
        self.assertGreater(asked, 3)

    def test_no_question_asked_in_what_someone_tells(self):
        """«Я шукав олівець… Де ж був олівець?» is the narrator's
        question in someone's mouth: a talk never asks it."""
        from nsm.__main__ import build
        talks = [item.text for item in build(["talk"], "uk", 400, 99, 5)]
        self.assertTrue(any("Я шукав" in t or "Я шукала" in t for t in talks))
        self.assertFalse([t for t in talks if "Де ж" in t])


if __name__ == "__main__":
    unittest.main()
