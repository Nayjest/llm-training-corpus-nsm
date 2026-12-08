"""python -m unittest nsm.test_steps

Steps records (core/steps.py): a job, its steps, which must come first,
and the tool each step takes. The test finds every answer of order
again by trying every order the job's steps can be done in: a step must
come before another if it does in every such order, can come first if
it does in one, can be done now if some order goes on with it after
what is done. A team's minutes are found again by running the work
minute by minute. The validator reads the job and the questions back
from the text, so a wrong answer, a step done before what it needs, a
tool the job takes missing from what someone has, or a step that takes
a time it does not in life fails.
"""

from __future__ import annotations

import functools
import itertools
import re
import unittest
from collections import Counter
from dataclasses import replace
from unittest import mock

from nsm import audit, validate
from nsm.core import steps
from nsm.core.realize import Language
from nsm.core.steps import Question, Record

LANGS = ("en", "es", "pl", "uk")
load = functools.cache(Language.load)


@functools.cache
def orders(task: str) -> list[tuple[str, ...]]:
    """Every order the job's steps can be done in."""
    needs = {s.id: set(s.needs) for s in steps.TASKS[task]}
    return [order for order in itertools.permutations(needs)
            if all(needs[s] <= set(order[:i]) for i, s in enumerate(order))]


def simulated(r: Record) -> tuple[int, list[bool], list[int]]:
    """The work run minute by minute: whoever has nothing in hand takes
    their next step once all it needs is done, or waits. When all is
    done, whether each waited, when each finished."""
    job = steps.TASKS[r.task]
    queue = [[k for k, p in enumerate(r.part) if p == who] for who in (0, 1)]
    doing, left, waited, end = [None, None], [0, 0], [False, False], [0, 0]
    done: set[str] = set()
    t = 0
    while len(done) < len(job):
        for who in (0, 1):
            if doing[who] is None and queue[who]:
                if set(job[queue[who][0]].needs) <= done:
                    doing[who] = queue[who].pop(0)
                    left[who] = r.minutes[doing[who]]
                else:
                    waited[who] = True
        t += 1
        for who in (0, 1):
            if doing[who] is not None:
                left[who] -= 1
                if left[who] == 0:
                    done.add(job[doing[who]].id)
                    end[who], doing[who] = t, None
    return t, waited, end


class Orders(unittest.TestCase):

    def test_the_job_is_one_of_its_own_orders(self):
        for task, job in steps.TASKS.items():
            self.assertIn(tuple(s.id for s in job), orders(task), task)

    def test_what_must_come_first_is_first_in_every_order(self):
        for task, job in steps.TASKS.items():
            for s in job:
                always = {t.id for t in job if all(o.index(t.id) < o.index(s.id) for o in orders(task))}
                self.assertEqual(steps.first(task, s.id), always, (task, s.id))

    def test_the_answers_by_every_order(self):
        for task, job in steps.TASKS.items():
            ids = [s.id for s in job]
            r = Record("plan", task, tuple(ids))
            self.assertEqual(set(steps.answer(r, Question("start"))), {o[0] for o in orders(task)})
            for a, b in itertools.permutations(ids, 2):
                self.assertEqual(steps.answer(r, Question("either", a, b)),
                                 any(o.index(a) < o.index(b) for o in orders(task)), (task, a, b))
            for k in range(1, len(ids)):
                for done in {o[:k] for o in orders(task)}:
                    q = Question("now", done=tuple(s for s in ids if s in done))
                    self.assertEqual(set(steps.answer(r, q)),
                                     {o[k] for o in orders(task) if set(o[:k]) == set(done)})

    def test_by_hand(self):
        tree = Record("plan", "tree", ("water", "dig", "fill", "set"), questions=(
            Question("start"), Question("before", "fill"), Question("either", "fill", "water")))
        self.assertEqual(steps.render(load("uk"), tree),
                         steps.__doc__.split("\n\n")[1].replace("\n    ", "\n").strip())
        soup = Record("tools", "soup", tuple(s.id for s in steps.TASKS["soup"]), 1,
                      ("knife", "hammer", "spoon"), (Question("which", "cut"), Question("purpose", "spoon"),
                                                     Question("need", "hammer")))
        self.assertEqual(steps.render(load("en"), soup).split("\n"), [
            "Mary wants to cook soup. To do it, Mary has to wash the vegetables, pour water into the"
            " pot, cut the vegetables, boil the water, put the vegetables into the water and stir"
            " the soup.", "Mary has a knife, a hammer and a spoon.",
            "> What will Mary need to cut the vegetables?", "< A knife.",
            "> What will Mary need the spoon for?", "< To stir the soup.",
            "> Will Mary need the hammer?", "< No."])
        done = replace(tree, person=1, questions=(Question("now", done=("dig", "set")),))
        self.assertEqual(steps.render(load("uk"), done).split("\n")[-2:], [
            "> Оля вже викопала яму й поставила саджанець у яму. Що тепер може зробити Оля?",
            "< Засипати яму землею або полити саджанець."])
        self.assertIn("> Іван уже викопав яму.", steps.render(
            load("uk"), replace(done, person=0, questions=(Question("now", done=("dig",)),))))

    def test_a_team_and_a_check_by_hand(self):
        team = Record("team", "soup", tuple(s.id for s in steps.TASKS["soup"]), people=(1, 0),
                      part=(0, 1, 0, 1, 0, 1), minutes=(3, 1, 5, 8, 1, 2),
                      questions=(Question("end"), Question("wait", who=0), Question("first"),
                                 Question("alone", who=1)))
        self.assertEqual(steps.render(load("uk"), team).split("\n")[1:], [
            "Оля і Іван хочуть разом зварити суп і починають одночасно. Кожен робить свої справи"
            " одну за одною, у тому порядку, в якому їх названо.",
            "Оля має помити овочі (3 хвилини), порізати овочі (5 хвилин) і покласти овочі у воду"
            " (1 хвилина). Іван має налити воду в каструлю (1 хвилина), закип'ятити воду"
            " (8 хвилин) і помішати суп (2 хвилини).",
            "Перш ніж порізати овочі, треба помити овочі. Перш ніж закип'ятити воду, треба налити"
            " воду в каструлю. Перш ніж покласти овочі у воду, треба порізати овочі й закип'ятити"
            " воду. Перш ніж помішати суп, треба покласти овочі у воду.",
            "> Через скільки хвилин усе буде зроблено?", "< Через 12 хвилин.",
            "> Чи доведеться Олі чекати?", "< Так.",
            "> Хто першим закінчить свою частину роботи?", "< Оля.",
            "> За скільки хвилин Іван зробив би все сам?", "< За 20 хвилин."])
        check = Record("check", "letter", tuple(s.id for s in steps.TASKS["letter"]),
                       people=(1, 3, 0), part=(0, 0, 1, 1, 0), done=("write", "address"),
                       questions=(Question("left"), Question("did", who=1), Question("whose", "fold")))
        self.assertEqual(steps.render(load("es"), check).split("\n"), [
            "María y Ana tenían que enviar una carta juntas. María tenía que escribir la carta,"
            " meter la carta en el sobre y echar la carta al buzón. Ana tenía que escribir la"
            " dirección en el sobre y pegar un sello en el sobre.",
            "María escribió la carta. Ana escribió la dirección en el sobre. No se hizo nada más."
            " Al final, Juan revisó el trabajo.",
            "> ¿Qué queda por hacer?",
            "< Meter la carta en el sobre, pegar un sello en el sobre y echar la carta al buzón.",
            "> ¿Hizo Ana todo lo que tenía que hacer?", "< No.",
            "> ¿Quién tenía que meter la carta en el sobre?", "< María."])
        # what was done, in the job's order: one step of each, then the other's again
        mixed = replace(check, done=("write", "address", "fold"))
        self.assertEqual(steps.render(load("uk"), mixed).split("\n")[1],
                         "Оля написала листа. Марічка написала адресу на конверті. Оля поклала листа"
                         " в конверт. Більше нічого не зроблено. Наприкінці Іван перевірив роботу.")
        self.assertEqual([took for took in (steps.took(load(c), n, "acc") for c, n in (
            ("uk", 21), ("uk", 22), ("uk", 11), ("pl", 21), ("pl", 22), ("pl", 1)))],
            ["21 хвилину", "22 хвилини", "11 хвилин", "21 minut", "22 minuty", "1 minutę"])

    def test_a_team_minute_by_minute(self):
        for r in steps.made():
            if r.kind != "team":
                continue
            end, waited, finished = simulated(r)
            self.assertEqual(steps.answer(r, Question("end")), end, r)
            self.assertEqual([steps.waits(r, who) for who in (0, 1)], waited, r)
            self.assertEqual([steps.finished(r, who) for who in (0, 1)], finished, r)
            self.assertEqual(steps.answer(r, Question("alone", who=0)), sum(r.minutes))
            self.assertLessEqual(end, sum(r.minutes))
            self.assertGreaterEqual(end, max(sum(t for t, p in zip(r.minutes, r.part) if p == who)
                                             for who in (0, 1)))

    def test_a_check_by_every_order(self):
        for r in steps.made():
            if r.kind != "check":
                continue
            ids = [s.id for s in steps.TASKS[r.task]]
            self.assertTrue(any(set(o[:len(r.done)]) == set(r.done) for o in orders(r.task)), r)
            self.assertEqual(steps.answer(r, Question("left")), [s for s in ids if s not in r.done])
            for who in (0, 1):
                mine = {s for s, p in zip(ids, r.part) if p == who}
                self.assertEqual(steps.answer(r, Question("did", who=who)), mine <= set(r.done))


class Records(unittest.TestCase):

    def test_kinds_jobs_and_balance(self):
        made = steps.made()
        self.assertEqual(Counter(r.kind for r in made), {k: steps.RECORDS for k in steps.KINDS})
        for kind in steps.KINDS:
            jobs = Counter(r.task for r in made if r.kind == kind)
            self.assertEqual(set(jobs), set(steps.TASKS))
            self.assertLessEqual(max(jobs.values()) - min(jobs.values()), 1, kind)
        half = steps.RECORDS // 2
        for kind in ("either", "need", "wait", "did"):
            self.assertEqual(Counter(steps.answer(r, q) for r in made for q in r.questions
                                     if q.kind == kind), {True: half, False: half}, kind)

    def test_what_is_asked_can_be_answered(self):
        for r in steps.made():
            for q in r.questions:
                if q.kind == "now":           # what some order has done by then, and more to do
                    self.assertTrue(any(set(o[:len(q.done)]) == set(q.done) for o in orders(r.task)))
                    self.assertTrue(steps.answer(r, q), r)
                if q.kind == "before":
                    self.assertGreaterEqual(len(steps.first(r.task, q.a)), 2, r)
                if q.kind == "either" and steps.answer(r, q):
                    self.assertNotIn(q.a, steps.first(r.task, q.b), r)   # neither needs the other

    def test_two_share_the_work(self):
        for r in steps.made():
            if r.kind not in ("team", "check"):
                continue
            self.assertEqual(len(set(r.people)), 3 if r.kind == "check" else 2, r)
            self.assertEqual(set(r.part), {0, 1}, r)
            if r.kind == "team":
                self.assertNotEqual(steps.finished(r, 0), steps.finished(r, 1), r)
                for s, t in zip(steps.TASKS[r.task], r.minutes):
                    self.assertTrue(s.minutes[0] <= t <= s.minutes[1], (r, s))
            else:
                self.assertTrue(r.done and len(r.done) < len(r.part), r)
                for q in r.questions:
                    if q.kind == "whose":
                        self.assertNotIn(q.a, r.done, r)

    def test_the_tools_someone_has(self):
        for r in steps.made():
            if r.kind != "tools":
                continue
            used = steps.tools_of(r.task)
            more = [t for t in r.tools if t not in used]
            self.assertLessEqual(set(used), set(r.tools), r)
            self.assertIn(len(more), (1, 2), r)
            for t in more:          # from another kind of work, none that does a step's job
                self.assertNotIn(steps.TOOLS[t], {steps.TOOLS[u] for u in used}, r)
                self.assertNotIn(steps.LIKE.get(t), used, r)

    def test_every_language_says_each_record_once(self):
        for code in LANGS:
            texts = [text for _, text in steps.records(load(code))]
            self.assertEqual(len(set(texts)), len(texts), code)
            self.assertFalse([t for t in texts if re.search(r"[{}]|  ", t)], code)


class Validator(unittest.TestCase):

    def mutated(self, code: str, change) -> list[str]:
        lang = load(code)
        records = [(r, changed) for r, text in steps.records(lang)
                   for changed in [change(lang, r, text)] if changed != text]
        with mock.patch.object(steps, "records", lambda _: records):
            return validate.stepped(lang)

    def test_a_wrong_answer_is_found(self):
        def wrong(lang, r, text):
            q = next(q for q in r.questions[::-1] if isinstance(steps.answer(r, q), bool))
            asked = f"> {steps.ask(lang, r, q)}\n< "    # a yes and no question: swapped
            return text.replace(asked + steps.said(lang, r, q, steps.answer(r, q)),
                                asked + steps.said(lang, r, q, not steps.answer(r, q)))
        for code in LANGS:
            found = self.mutated(code, wrong)
            self.assertEqual(len(found), len(steps.made()), code)
            self.assertTrue(all("the job gives" in f for f in found), found[:3])

    def test_a_step_done_before_what_it_needs_is_found(self):
        def early(lang, r, text):
            q = r.questions[0]
            if q.kind != "now":
                return text
            late = next(s.id for s in steps.TASKS[r.task] if s.needs)      # done alone
            return text.replace(steps.ask(lang, r, q), steps.ask(lang, r, replace(q, done=(late,))))
        found = self.mutated("pl", early)
        self.assertEqual(len(found), steps.RECORDS // 2)
        self.assertTrue(all("done before what it needs" in f for f in found), found[:3])

    def test_a_time_a_step_does_not_take_is_found(self):
        def slow(lang, r, text):
            if r.kind != "team":
                return text
            k = len(r.minutes) - 1
            longer = replace(r, minutes=r.minutes[:k] + (r.minutes[k] + 20,))
            return text.replace(steps.parts(lang, r), steps.parts(lang, longer))
        for code in LANGS:
            found = self.mutated(code, slow)
            self.assertEqual(len([f for f in found if "minutes, not" in f]), steps.RECORDS, code)
            self.assertTrue(all("minutes, not" in f or "the job gives" in f for f in found))

    def test_a_check_out_of_order_is_found(self):
        def early(lang, r, text):
            if r.kind != "check":
                return text
            late = [s.id for s in steps.TASKS[r.task] if s.id not in r.done
                    and not set(s.needs) <= set(r.done)]
            if not late:
                return text
            more = replace(r, done=tuple(s.id for s in steps.TASKS[r.task]
                                         if s.id in r.done or s.id == late[0]))
            return text.replace(steps.checked(lang, r), steps.checked(lang, more))
        moved = [r for r in steps.made() if r.kind == "check" and any(
            s.id not in r.done and not set(s.needs) <= set(r.done) for s in steps.TASKS[r.task])]
        found = [f for f in self.mutated("uk", early) if "done before what it needs" in f]
        self.assertEqual(len(found), len(moved))
        self.assertGreater(len(moved), steps.RECORDS // 3)

    def test_a_tool_missing_or_alike_is_found(self):
        def short(lang, r, text):
            if r.kind != "tools":
                return text
            used = steps.tools_of(r.task)
            alike = next((t for t in steps.TOOLS if steps.TOOLS[t] == steps.TOOLS[used[0]]
                          and t not in used), None)       # none left in the garden: just gone
            tools = tuple(alike if t == used[0] else t for t in r.tools if alike or t != used[0])
            return text.replace(steps.has(lang, r), steps.has(lang, replace(r, tools=tools)))
        found = self.mutated("uk", short)
        self.assertTrue(all("lacks a tool" in f or "could do a step too" in f
                            or "is no question" in f for f in found), found[:3])
        self.assertEqual(len([f for f in found if "lacks a tool" in f]), steps.RECORDS)

    def test_the_audit_wants_every_form(self):
        lang = load("es")
        self.assertEqual(audit.stepping(lang), [])
        tools = dict(lang.steps["tools"], saw={"a": "una sierra"})
        soup = dict(lang.steps["tasks"]["soup"])
        soup["steps"] = dict(soup["steps"], wash={"do": "lavar las verduras"})
        broken = replace(lang, steps=dict(lang.steps, tools=tools,
                                          tasks=dict(lang.steps["tasks"], soup=soup)))
        self.assertEqual(audit.stepping(broken), [
            "steps tools saw: no the", "steps tasks soup wash: no done, or none by gender"])
        pl = load("pl")
        self.assertEqual(audit.stepping(pl), [])
        minutes = dict(pl.steps["minutes"], acc={"one": "minutę", "few": "minuty"})
        broken = replace(pl, steps=dict(pl.steps, wait={"m": pl.steps["wait"]["m"]}, minutes=minutes))
        self.assertEqual(audit.stepping(broken), [
            "steps wait: a template, or one for each gender (m, f)", "steps minutes acc: no many"])


if __name__ == "__main__":
    unittest.main()
