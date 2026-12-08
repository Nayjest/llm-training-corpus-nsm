"""python -m unittest nsm.test_steps

Steps records (core/steps.py): a job, its steps, which must come first,
and the tool each step takes. The test finds every answer of order
again by trying every order the job's steps can be done in: a step must
come before another if it does in every such order, can come first if
it does in one, can be done now if some order goes on with it after
what is done. The validator reads the job and the questions back from
the text, so a wrong answer, a step done before what it needs or a tool
the job takes missing from what someone has fails.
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


class Records(unittest.TestCase):

    def test_kinds_jobs_and_balance(self):
        made = steps.made()
        self.assertEqual(Counter(r.kind for r in made), {k: steps.RECORDS for k in steps.KINDS})
        for kind in steps.KINDS:
            jobs = Counter(r.task for r in made if r.kind == kind)
            self.assertEqual(set(jobs), set(steps.TASKS))
            self.assertLessEqual(max(jobs.values()) - min(jobs.values()), 1, kind)
        half = steps.RECORDS // 2
        for kind in ("either", "need"):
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
        records = [(r, change(lang, r, text)) for r, text in steps.records(lang)]
        with mock.patch.object(steps, "records", lambda _: records):
            return validate.stepped(lang)

    def test_the_records_are_clean(self):
        for code in LANGS:
            self.assertEqual(self.mutated(code, lambda lang, r, text: text), [], code)

    def test_a_wrong_answer_is_found(self):
        def wrong(lang, r, text):
            q = r.questions[-1]                 # either or need: yes and no swapped
            lines = text.split("\n")
            lines[-1] = "< " + steps.said(lang, r, q, not steps.answer(r, q))
            return "\n".join(lines)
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


if __name__ == "__main__":
    unittest.main()
