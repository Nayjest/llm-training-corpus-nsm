"""python -m unittest nsm.test_mind

Mind records (core/mind.py): who saw what happen in a room and who was
told what, then where a thing is, where someone will look for it,
whether they know, and where one thinks another will look. `minds`
follows the events one by one; the test finds each belief again from
the last event its holder saw or was told, and each belief about a
belief from the last event both of them saw (or one told the other).
The validator reads the people, the box and the events back from the
text, so a wrong answer, an event that breaks the rule or a question of
someone the record does not name fails.
"""

from __future__ import annotations

import functools
import itertools
import unittest
from collections import Counter
from dataclasses import replace
from unittest import mock

from nsm import audit, validate
from nsm.core import mind
from nsm.core.mind import Event, Question, Record
from nsm.core.realize import Language

LANGS = ("en", "es", "pl", "uk")
load = functools.cache(Language.load)


def last_seen(r: Record):
    """Where the thing is (what the box holds), each one's belief and
    each one's belief of another's, each from the last event that
    reached them: no state carried from event to event but who is in."""
    n = len(r.people)
    start = r.thing if r.kind == "contents" else ""
    inside, reached = set(range(n)), []         # per event: who saw it or was told
    for e in r.events:
        if e.kind == "leave":
            inside.discard(e.who)
        elif e.kind == "back":
            inside.add(e.who)
        reached.append(frozenset({e.who, e.to}) if e.kind == "tell" else frozenset(inside))

    def says(e: Event) -> str:
        return r.inside if e.kind == "open" else e.what

    telling = ("put", "move", "open", "tell")
    actual = next((e.what for e in reversed(r.events) if e.kind in ("put", "move")),
                  r.inside if r.kind == "contents" else "")
    belief = [next((says(e) for e, who in zip(reversed(r.events), reversed(reached))
                    if e.kind in telling and p in who and (e.kind, e.who) != ("tell", p)), start)
              for p in range(n)]                    # telling changes the teller's mind in nothing
    nested = {(a, b): next((says(e) for e, who in zip(reversed(r.events), reversed(reached))
                            if e.kind in telling and {a, b} <= who), start)
              for a, b in itertools.permutations(range(n), 2)}
    return actual, belief, nested


def moved(people, *events, questions=()) -> Record:
    return Record("moved", people, "ball", tuple(events), questions=questions)


class Minds(unittest.TestCase):

    def test_the_box_task(self):
        # Sally puts the ball in the basket and leaves; Anne moves it
        r = moved((1, 3), Event("put", 0, what="basket"), Event("leave", 0),
                  Event("move", 1, what="box"), Event("back", 0))
        self.assertTrue(mind.consistent(r))
        self.assertEqual(mind.answer(r, Question("where")), "box")
        self.assertEqual(mind.answer(r, Question("look", 0)), "basket")
        self.assertEqual(mind.answer(r, Question("look", 1)), "box")
        self.assertFalse(mind.answer(r, Question("knows", 0)))
        self.assertTrue(mind.answer(r, Question("knows", 1)))
        self.assertEqual(mind.answer(r, Question("thinks", 1, 0)), "basket")   # Anne knows Sally is wrong
        self.assertEqual(mind.answer(r, Question("thinks", 0, 1)), "basket")   # Sally knows nothing of it

    def test_a_box_from_under_another_thing(self):
        # candies on the box, buttons inside: one out, one shown, one opens
        r = Record("contents", (0, 1, 2), "candies",
                   (Event("leave", 1), Event("open", 0)), "buttons")
        self.assertTrue(mind.consistent(r))
        self.assertEqual(mind.answer(r, Question("real")), "buttons")
        self.assertEqual(mind.answer(r, Question("look", 1)), "candies")
        self.assertEqual(mind.answer(r, Question("look", 2)), "buttons")     # shown it
        self.assertEqual(mind.answer(r, Question("thinks", 2, 1)), "candies")
        self.assertEqual(mind.answer(r, Question("thinks", 1, 2)), "candies")
        self.assertEqual(mind.answer(r, Question("thinks", 0, 2)), "buttons")
        uk = load("uk")
        self.assertIn("показав усім у кімнаті, що в ній ґудзики", mind.opening(uk, r)[1])
        alone = replace(r, events=(Event("leave", 1), Event("leave", 2), Event("open", 0)))
        self.assertIn("побачив, що в ній ґудзики", mind.opening(uk, alone)[1])

    def test_a_lie_and_who_knows_of_it(self):
        r = moved((0, 1), Event("put", 0, what="basket"), Event("leave", 1),
                  Event("move", 0, what="box"), Event("back", 1), Event("tell", 0, 1, "bag"))
        self.assertEqual(mind.telling(r), "lie")
        self.assertEqual(mind.answer(r, Question("look", 1)), "bag")
        self.assertFalse(mind.answer(r, Question("knows", 1)))
        self.assertEqual(mind.answer(r, Question("thinks", 0, 1)), "bag")   # the liar knows it took
        self.assertEqual(mind.answer(r, Question("thinks", 1, 0)), "bag")   # the one told trusts them
        sincere = replace(r, events=r.events[:-1] + (Event("tell", 0, 1, "box"),))
        self.assertEqual(mind.telling(sincere), "sincere")
        self.assertTrue(mind.answer(sincere, Question("knows", 1)))

    def test_a_belief_about_a_belief(self):
        # Oля puts it away; Тарас leaves; Марічка moves it; Оля leaves;
        # Тарас comes back and Марічка lies to him
        r = moved((1, 2, 3), Event("put", 0, what="drawer"), Event("leave", 1),
                  Event("move", 2, what="bag"), Event("leave", 0), Event("back", 1),
                  Event("tell", 2, 1, "cupboard"),
                  questions=(Question("where"), Question("look", 1), Question("knows", 0),
                             Question("thinks", 0, 1)))
        self.assertEqual(mind.answer(r, Question("thinks", 0, 1)), "drawer")
        self.assertEqual(mind.answer(r, Question("thinks", 1, 0)), "drawer")
        self.assertEqual(mind.answer(r, Question("thinks", 0, 2)), "bag")
        self.assertEqual(mind.answer(r, Question("thinks", 2, 0)), "bag")
        self.assertEqual(mind.answer(r, Question("thinks", 1, 2)), "cupboard")
        self.assertEqual(mind.render(load("uk"), r).split("\n")[1:], [
            "Оля, Тарас і Марічка в кімнаті. Оля поклала м'яч у шухляду. Тарас вийшов з кімнати."
            " Марічка переклала м'яч у сумку. Оля вийшла з кімнати. Тарас повернувся в кімнату."
            " Марічка сказала Тарасові, що м'яч у шафі.",
            "> Де зараз м'яч?", "< У сумці.",
            "> Де Тарас шукатиме м'яч?", "< У шафі.",
            "> Чи знає Оля, де м'яч?", "< Так.",
            "> Де, на думку Олі, Тарас шукатиме м'яч?", "< У шухляді."])
        self.assertEqual(mind.render(load("en"), r).split("\n")[1:], [
            "Mary, Peter and Anna are in the room. Mary put the ball in the drawer. Peter left"
            " the room. Anna moved the ball into the bag. Mary left the room. Peter came back"
            " into the room. Anna told Peter that the ball was in the cupboard.",
            "> Where is the ball now?", "< In the bag.",
            "> Where will Peter look for the ball?", "< In the cupboard.",
            "> Does Mary know where the ball is?", "< Yes.",
            "> Where does Mary think Peter will look for the ball?", "< In the drawer."])

    def test_what_breaks_the_rule(self):
        put = Event("put", 0, what="basket")
        for events in ((put, Event("leave", 1), Event("move", 1, what="box")),   # one out acts
                       (put, Event("back", 1)),                                  # one in comes back
                       (put, Event("tell", 0, 1, "box")),                        # the third hears
                       (put, Event("leave", 0), Event("leave", 0))):
            self.assertIsNone(mind.minds(moved((0, 1, 2), *events)), events)
        self.assertFalse(mind.consistent(moved((0, 1), Event("leave", 1))))      # never put away
        self.assertFalse(mind.consistent(Record("contents", (0, 1), "candies", (Event("open", 0),),
                                                "candies")))                     # what it says it is

    def test_every_belief_is_the_last_event_that_reached_them(self):
        for r in mind.made():
            self.assertEqual(mind.minds(r), last_seen(r), r)


class Records(unittest.TestCase):

    def test_the_events_keep_the_rule_and_someone_is_wrong(self):
        for r in mind.made():
            self.assertTrue(mind.consistent(r), r)
            actual, belief, _ = mind.minds(r)
            self.assertIn(False, [b == actual for b in belief], r)
            if r.kind == "contents":
                self.assertIn("open", [e.kind for e in r.events], r)

    def test_no_event_undoes_the_last_or_repeats_it(self):
        undo = {"leave": "back", "back": "leave"}
        for r in mind.made():
            for a, b in zip(r.events, r.events[1:]):
                self.assertNotEqual(a, b, r)
                self.assertFalse(a.kind in undo and b == Event(undo[a.kind], a.who), r)

    def test_a_telling_tells_one_who_does_not_know_something_new(self):
        for r in mind.made():
            tells = [i for i, e in enumerate(r.events) if e.kind == "tell"]
            self.assertLessEqual(len(tells), 1, r)
            for i in tells:
                e = r.events[i]
                actual, belief, _ = mind.minds(replace(r, events=r.events[:i]))
                self.assertNotEqual(belief[e.to], actual, r)
                self.assertNotEqual(belief[e.to], e.what, r)
                self.assertEqual(mind.present(r)[i], {e.who, e.to}, r)

    def test_tellings_and_answers_are_balanced(self):
        made = mind.made()
        self.assertEqual(len(made), mind.RECORDS * len(mind.KINDS))
        for kind in mind.KINDS:
            told = Counter(mind.telling(r) for r in made if r.kind == kind)
            self.assertEqual(told, {"": mind.RECORDS // 2, "sincere": mind.RECORDS // 4,
                                    "lie": mind.RECORDS // 4}, kind)
            answers = Counter()
            for r in made:
                if r.kind != kind:
                    continue
                actual, belief, nested = mind.minds(r)
                self.assertEqual([q.kind for q in r.questions][1:], ["look", "knows", "thinks"])
                look, knows, thinks = r.questions[1:]
                answers["look", belief[look.a] == actual] += 1
                answers["knows", mind.answer(r, knows)] += 1
                answers["thinks", nested[thinks.a, thinks.b] == belief[thinks.b]] += 1
            self.assertEqual(set(answers.values()), {mind.RECORDS // 2}, (kind, answers))

    def test_every_language_says_each_record_once(self):
        for code in LANGS:
            texts = [text for _, text in mind.records(load(code))]
            self.assertEqual(len(set(texts)), len(texts), code)
            self.assertFalse([t for t in texts if "{" in t or "  " in t], code)

    def test_each_name_has_its_gender(self):
        # the verb is the person's gender: a man's name at an even place
        for code in LANGS:
            lang = load(code)
            for i, entry in enumerate(lang.names[:mind.PEOPLE]):
                self.assertEqual(entry["gender"], "mf"[i % 2], (code, entry["name"]))


class Validator(unittest.TestCase):

    def mutated(self, code: str, change) -> list[str]:
        lang = load(code)
        records = [(r, change(lang, r, text)) for r, text in mind.records(lang)]
        with mock.patch.object(mind, "records", lambda _: records):
            return validate.minded(lang)

    def test_the_records_are_clean(self):
        for code in LANGS:
            self.assertEqual(self.mutated(code, lambda lang, r, text: text), [], code)

    def test_a_wrong_answer_is_found(self):
        def wrong(lang, r, text):
            q = r.questions[-1]
            value = mind.answer(r, q)
            other = next(v for v in (*mind.PLACES, *mind.LABELS, *mind.INSIDE)
                         if v != value and (r.kind == "contents") == (v not in mind.PLACES))
            lines = text.split("\n")
            lines[-1] = "< " + mind.said(lang, r, other)
            return "\n".join(lines)
        for code in LANGS:
            found = self.mutated(code, wrong)
            self.assertEqual(len(found), len(mind.made()), code)
            self.assertTrue(all("what happened gives" in f for f in found), found[:3])

    def test_an_event_that_breaks_the_rule_is_found(self):
        # the first one to leave said to come back instead: one in comes back
        def broken(lang, r, text):
            e = next(e for e in r.events if e.kind == "leave")
            return text.replace(lang.fill(mind.event(lang, r, e)),
                                lang.fill(mind.event(lang, r, replace(e, kind="back"))), 1)
        made = [r for r in mind.made() if any(e.kind == "leave" for e in r.events)]
        self.assertGreater(len(made), len(mind.made()) * 0.9)
        for code in LANGS:
            found = self.mutated(code, lambda lang, r, text: broken(lang, r, text)
                                 if r in made else text)
            self.assertEqual(len(found), len(made), code)
            self.assertTrue(all("break the rule" in f for f in found), found[:3])

    def test_a_question_of_someone_not_named_is_found(self):
        def other(lang, r, text):
            q = r.questions[1]
            stranger = next(i for i in range(mind.PEOPLE)
                            if i not in r.people and i % 2 == r.people[q.a] % 2)
            people = tuple(stranger if i == q.a else p for i, p in enumerate(r.people))
            return text.replace(mind.ask(lang, r, q), mind.ask(lang, replace(r, people=people), q))
        found = self.mutated("pl", other)
        self.assertEqual(len(found), len(mind.made()))
        self.assertTrue(all("asks of someone not named" in f for f in found), found[:3])

    def test_the_audit_wants_every_form(self):
        lang = load("pl")
        self.assertEqual(audit.minding(lang), [])
        things = dict(lang.mind["things"], ball={"nom": "piłka", "acc": "piłkę"})
        show = {"m": lang.mind["show"]["m"]}
        self.assertEqual(audit.minding(replace(lang, mind=dict(lang.mind, things=things, show=show))),
                         ["mind show: no f", "mind things ball: no gen"])


if __name__ == "__main__":
    unittest.main()
