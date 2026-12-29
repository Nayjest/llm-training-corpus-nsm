"""Counterfactual universal rules. Two independent chains meet at a common predicate."""
from dataclasses import replace
from functools import cache, lru_cache
from itertools import permutations
import re

from nsm.core import logic
from nsm.core.dialogue.words import spelling
from nsm.core.realize import Language
from .world import Family, Trace, f


def premises(preds, x, y, z):
    p, q, s, t, u, v, w = preds
    return tuple(logic.Says("all" if positive else "none", a, b) for a, b, positive in
                 ((p, q, True), (s, t, True), (q, u, x), (t, u, y), (q, v, z), (t, w, not z)))


@cache
def decisions(x, y, z):
    # The native solver enumerates possible types. Predicate renaming preserves
    # every such type, so enumerate once for each assignment of the three signs.
    predicates = logic.PREDICATES[:7]
    facts = tuple(logic.Fact(i, predicates[2*i], True) for i in range(2))
    rec = logic.Record("chain", True, (0, 1), premises(predicates, x, y, z), facts)
    if not logic.consistent(rec):
        raise ValueError(rec)
    return tuple(logic.answer(rec, logic.Question(i, pred)) for i in range(2) for pred in predicates[4:])


def draw(rng):
    preds = rng.sample(logic.PREDICATES, 7)
    p, q, s, t, u, v, w = preds
    z = rng.randrange(2)
    facts = (logic.Fact(0, p, True), logic.Fact(1, s, True))

    def branch(x, y):
        rules = premises(preds, x, y, z)
        queries = [f("deduce", who, pred) for who in "AB" for pred in (u, v, w)]
        answers = dict(zip(queries, decisions(x, y, z), strict=True))
        events = tuple(f("assert", a) for a in facts)
        return Trace((f("rules", rules),), events, ((), facts[:1], facts), answers)

    key = ("logic", u, *sorted(((p, q, v), (s, t, w))))
    return Family(key, {"nn": branch(0, 0), "ny": branch(0, 1),
                        "yn": branch(1, 0), "yy": branch(1, 1)},
                  (("nn", "ny", "rule"), ("nn", "yn", "rule"),
                   ("ny", "yy", "rule"), ("yn", "yy", "rule")))


def story(view, trace, *, reverse=False):
    lang = view.lang
    rng = view.rng("premises")
    rules = [replace(s, wording=rng.randrange(logic.WORDINGS)) for s in trace.facts[0].args[0]]
    rng.shuffle(rules)
    facts = tuple(replace(trace.events["AB".index(p)].args[0], form=rng.randrange(logic.WORDINGS))
                  for p in view.pair)
    if reverse:
        # Move the fully worded facts. Redrawing the forms in the opposite
        # order can change a verb as well as which person is named first.
        facts = facts[::-1]
    rec = logic.Record("chain", True, tuple(view.cast[:2]), tuple(rules), facts)
    # Keep the rule with the story. A rule on a line by itself becomes
    # a system message in the release chat renderer.
    return " ".join(logic.opening(lang, rec))


def question(view, p, pred):
    form = view.rng(("deduce", pred)).randrange(logic.count(view.lang, pred))
    rec = logic.Record("chain", True, tuple(view.cast[:2]), (), ())
    return logic.ask(view.lang, rec, logic.Question("AB".index(p), pred, form=form))


@cache
def dictionary(code):
    lang = Language.load(code)
    rules, facts, questions = {}, {}, {}
    rec = logic.Record("chain", True, tuple(range(len(lang.names))), (), ())
    for p, q in permutations(logic.PREDICATES, 2):
        for form in logic.UNIVERSAL:
            for i in range(logic.WORDINGS):
                line = logic.statement(lang, logic.Says(form, p, q, i))
                rules[spelling(code, lang.fill(line))] = (p, q, form == "all")
    for p in logic.PREDICATES:
        for i in range(logic.count(lang, p)):
            for who in rec.people:
                fact = logic.fact(lang, rec, logic.Fact(who, p, True, i))
                ask = logic.ask(lang, rec, logic.Question(who, p, form=i))
                facts[spelling(code, lang.fill(fact))] = (who, p)
                questions[ask] = (who, p)
    return rules, facts, questions


@lru_cache(maxsize=256)
def implications(code, story):
    lang = Language.load(code)
    header = lang.fill(lang.logic["rule"]) + " "
    text = story.removeprefix(header)
    rules, facts, _ = dictionary(code)
    lines = re.split(r"(?<=\.) ", spelling(code, text))
    if (text == story or len(set(lines)) != 8 or len(lines) != 8
            or not all(s in rules for s in lines[:6])
            or not all(s in facts for s in lines[6:])):
        raise ValueError(story)
    subjects = dict(facts[s] for s in lines[6:])
    return subjects, [rules[s] for s in lines[:6]]


def solve(code, story, question):
    """Read the printed graph and follow implications to a fixed point."""
    lang = Language.load(code)
    subjects, rules = implications(code, story)
    questions = dictionary(code)[2]
    if question not in questions:
        raise ValueError(question)
    who, pred = questions[question]
    if who not in subjects or len(subjects) != 2:
        raise ValueError(question)
    known = {subjects[who]: True}
    length = 0
    while length != len(known):
        length = len(known)
        for p, q, sign in rules:
            if known.get(p):
                if known.setdefault(q, sign) != sign:
                    raise ValueError("conflicting conclusions")
    return logic.said(lang, known.get(pred))
