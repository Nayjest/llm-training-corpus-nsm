"""python -m unittest nsm.test_episode

Episode records (core/episode.py): a plan with two fallbacks, the ways
tried until one works, and what follows. The test runs the plan against
the world itself — a person tries the ways in order and stops at the
first that does not fail — and finds every answer again from such runs:
the actual one, and the one where a single way is imagined otherwise.
The validator reads the record back from the text, so a wrong answer, a
question the story does not settle or a story the grammar cannot tell
fails.
"""

from __future__ import annotations

import functools
import unittest
from collections import Counter
from dataclasses import replace
from unittest import mock

from nsm import audit, validate
from nsm.core import episode
from nsm.core.episode import WAYS, Question, Record
from nsm.core.realize import Language

LANGS = ("en", "es", "pl", "uk")
load = functools.cache(Language.load)


def run(failing: set[int]) -> int:
    """The way a person who follows the plan ends up taking where these
    ways fail: the first that does not; WAYS where none works."""
    return next((w for w in range(WAYS) if w not in failing), WAYS)


def failing(r: Record) -> set[int]:
    return set(range(min(r.fails, WAYS)))


def by_running(r: Record, q: Question):
    """Each answer from runs of the plan, not from the record's fields."""
    taken = run(failing(r))
    if q.kind == "why":                       # the way before was tried and failed
        assert q.way - 1 in failing(r) and q.way <= taken
        return q.way - 1
    if q.kind == "would":                     # one way imagined otherwise
        imagined = failing(r) - {q.cf - 1} if q.ok else failing(r) | {q.cf - 1}
        then = run(imagined)
        return (True, q.cf) if then >= q.cf else (False, then)
    if q.kind == "plan_if":
        return run(set(range(q.way + 1)))
    if q.kind == "how":
        return taken if taken < WAYS else None
    if q.kind == "done":
        return taken < WAYS
    return q.kind == "easier"


class Answers(unittest.TestCase):

    def test_every_answer_is_what_running_the_plan_gives(self):
        for r in episode.made():
            for q in r.questions:
                self.assertEqual(episode.answer(r, q), by_running(r, q), (r, q))

    def test_a_counterfactual_changes_something(self):
        # imagined otherwise, a way the person really took is not asked of
        for r in episode.made():
            for q in r.questions:
                if q.kind == "would":
                    self.assertNotEqual(run(failing(r)), run(
                        failing(r) - {q.cf - 1} if q.ok else failing(r) | {q.cf - 1}), r)

    def test_the_ways_of_telling_are_all_there(self):
        made = episode.made()
        self.assertEqual(len(made), episode.RECORDS * len(episode.KINDS))
        self.assertTrue(all(episode.consistent(r) for r in made))
        told = Counter((r.kind, r.first, r.said, r.late) for r in made)
        self.assertEqual(set(told), {("detour", False, False, False), ("detour", True, False, False),
                                     ("detour", False, True, False), ("detour", True, True, False),
                                     ("irony", False, False, False), ("irony", False, False, True)})
        self.assertEqual({(r.errand, r.kind) for r in made},
                         {(e, k) for e in episode.ERRANDS for k in episode.KINDS})
        self.assertEqual({r.fails for r in made if r.kind == "detour"}, {1, 2, 3})
        self.assertEqual({r.fails for r in made if r.kind == "irony"}, {0, 1, 2})

    def test_yes_and_no_are_asked_about_as_often(self):
        would = Counter(episode.answer(r, q)[0] for r in episode.made() for q in r.questions
                        if q.kind == "would")
        self.assertLess(abs(would[True] - would[False]), len(episode.made()) // 8)

    def test_every_language_tells_each_record(self):
        for code in LANGS:
            texts = [text for _, text in episode.records(load(code))]
            self.assertEqual(len(texts), len(set(texts)), code)
            self.assertFalse([t for t in texts if "{" in t or "  " in t or " ." in t], code)


class Validator(unittest.TestCase):

    def mutated(self, code: str, change) -> list[str]:
        lang = load(code)
        records = [(r, changed) for r, text in episode.records(lang)
                   for changed in [change(lang, r, text)] if changed != text]
        with mock.patch.object(episode, "records", lambda _: records):
            return validate.episodes(lang)

    def test_the_records_are_clean(self):
        for code in LANGS:
            self.assertEqual(validate.episodes(load(code)), [], code)

    def test_a_wrong_answer_is_found(self):
        def wrong(lang, r, text):
            q = next((q for q in r.questions if q.kind == "plan_if"), None)
            if q is None:
                return text
            lines = text.split("\n")
            at = lines.index("> " + episode.ask(lang, r, q))
            lines[at + 1] = "< " + episode.said(lang, r, q, (q.way + 2) % WAYS)
            return "\n".join(lines)
        for code in LANGS:
            found = self.mutated(code, wrong)
            asked = [r for r in episode.made() if any(q.kind == "plan_if" for q in r.questions)]
            self.assertGreater(len(asked), len(episode.made()) * 0.8)
            self.assertEqual(len(found), len(asked), code)
            self.assertTrue(all("the plan and the tries give" in f for f in found), found[:3])

    def test_a_counterfactual_of_what_happened_anyway_is_found(self):
        # "had the way that failed failed": nothing imagined
        def idle(lang, r, text):
            q = next((q for q in r.questions if q.kind == "would" and q.ok), None)
            if q is None:
                return text
            return text.replace(episode.ask(lang, r, q), episode.ask(lang, r, replace(q, ok=False)))
        for code in ("en", "uk"):
            found = self.mutated(code, idle)
            self.assertTrue(found and all("does not settle" in f for f in found), found[:3])

    def test_a_story_the_grammar_does_not_tell_is_found(self):
        # a way that worked said to have failed, the story going on as before
        def broken(lang, r, text):
            if not r.reached or r.kind != "detour":
                return text
            s = episode._Say(lang, r)
            w = r.fails
            good = s.section("and_clause" if s.e["ways"][r.ways[w]].get("clause") else "and",
                             get=s.way(w, "get"))
            return text.replace(good, s.section("but", fail=s.way(w, "fail")), 1)
        for code in LANGS:
            found = self.mutated(code, broken)
            self.assertTrue(found, code)
            self.assertTrue(all("stories the grammar tells" in f for f in found), found[:3])

    def test_the_audit_wants_every_form(self):
        lang = load("uk")
        self.assertEqual(audit.episoding(lang), [])
        errands = dict(lang.episode["errands"])
        pie = dict(errands["pie"], ways=dict(errands["pie"]["ways"]))
        pie["ways"]["shop"] = {k: v for k, v in pie["ways"]["shop"].items() if k != "would"}
        errands["pie"] = dict(pie, goal="{a[nom]} {c}")
        gaps = audit.episoding(replace(lang, episode=dict(lang.episode, errands=errands)))
        self.assertEqual(sorted(gaps), ["episode errands.pie.goal: a slot {c} the English does not fill",
                                        "episode errands.pie.ways.shop.would: missing"])


if __name__ == "__main__":
    unittest.main()
