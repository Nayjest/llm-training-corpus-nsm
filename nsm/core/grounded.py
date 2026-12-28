"""Related one-word questions in the fresh instruction stream.

Two people keep a fact each. A third fact can move between them, so
even after a change both candidate names are still in the text. Each
question starts a new exchange, with no previous answer to copy.
"""

from __future__ import annotations

import random
import re
from dataclasses import replace

from nsm.core import logic, passage, together
from nsm.core.realize import Language

# Reading and sleeping stay outside the fresh stream (F40).
PREDICATES = tuple(p for p in logic.PREDICATES if p not in ("read", "sleep"))


def forms(lang: Language, pred: str) -> list[int]:
    """Keep the name in the nominative and the predicate joinable to another."""
    return [i for i in range(logic.count(lang, pred))
            if not logic.own(lang, logic.Fact(0, pred, True, i))]


def question(lang: Language, pred: str, form: int) -> str:
    return lang.fill(lang.form["who"].format(p=logic.words(lang, pred, form)["sg"]))


def family(lang: Language, people: tuple[int, int], side: int, rng: random.Random):
    """Ask about both people. Rephrase a question and, separately, a fact."""
    def fact(who, pred):
        return logic.Fact(who, pred, True, rng.choice(forms(lang, pred)))

    def alternate(f):
        asked = question(lang, f.pred, f.form)
        options = [i for i in forms(lang, f.pred) if question(lang, f.pred, i) != asked]
        return replace(f, form=rng.choice(options))

    left, right, pred, extra = rng.sample(PREDICATES, 4)
    anchors = (fact(0, left), fact(1, right))
    target = fact(side, pred)
    other = anchors[1 - side]
    changed = replace(target, who=other.who)
    detail = fact(other.who, extra)
    first = rng.choice((True, False))

    def scene(focus, added=()):
        facts = ((focus,) + anchors if first else anchors + (focus,)) + added
        # Preserve the order of the people even when their first fact moves.
        return logic.Record("form", False, people, (), tuple(sorted(facts, key=lambda f: f.who)))

    base, moved = scene(target), scene(changed)
    ask = question(lang, pred, target.form)
    suffix = rng.choice(["", *lang.choices["name"]])

    def exchange(task, record, asked, wording):
        who, = (f.who for f in record.facts if f.pred == asked and f.yes)
        name = logic.name(lang, people[who])
        sentences = [lang.fill(s) for s in logic.facts_said(lang, record, record.facts)]
        if task == "fact_gap":
            span = sentences[who].replace(name, passage.GAP, 1)
            wording = rng.choice(passage.gap_questions(lang.code, span))
        elif suffix:
            wording += "\n" + suffix
        return task, " ".join(sentences) + "\n" + wording, name + "."

    gap = exchange("fact_gap", base, pred, "")
    reword, retell = alternate(target), alternate(other)
    retold = replace(base, facts=tuple(retell if f == other else f for f in base.facts))
    ask_other = question(lang, other.pred, other.form)
    kept = anchors[side]
    return [
        gap,
        exchange("fact_open", base, pred, ask),
        exchange("fact_other", base, other.pred, ask_other),
        exchange("fact_reword", base, pred, question(lang, pred, reword.form)),
        exchange("fact_retold", retold, other.pred, ask_other),
        exchange("fact_changed", moved, pred, ask),
        exchange("fact_kept", moved, kept.pred, question(lang, kept.pred, kept.form)),
        exchange("fact_extra", scene(target, (detail,)), pred, ask),
    ]


def read_facts(lang: Language, text: str) -> list[logic.Fact]:
    """Recover the subject and each predicate from the two sentences alone."""
    names = {entry["name"]: i for i, entry in enumerate(lang.names)}
    everyone = logic.Record("form", False, tuple(range(len(lang.names))), (), ())

    def said(fs):
        return lang.fill(" ".join(logic.facts_said(lang, everyone, fs)))

    facts = []
    sentences = re.split(r"(?<=\.) ", text)
    if len(sentences) != 2:
        raise ValueError("two sentences required")
    for sentence in sentences:
        who = names.get(sentence.partition(" ")[0])
        if who is None or any(f.who == who for f in facts):
            raise ValueError("two different people required")
        known = {}
        for pred in PREDICATES:
            for i in forms(lang, pred):
                f = logic.Fact(who, pred, True, i)
                known[lang.fill(logic.fact(lang, everyone, f))] = f
        found = together.read(sentence, known, said, lambda f: f.who, most=2)
        if not found:
            raise ValueError("unknown fact")
        facts.extend(found)
    if len({f.pred for f in facts}) != len(facts):
        raise ValueError("each predicate must identify one person")
    return facts


def read_answer(lang: Language, text: str, asked: str) -> str:
    """Answer independently of the draw, the task label and its other exchanges."""
    facts = read_facts(lang, text)
    if passage.GAP in asked:
        matches = []
        for sentence in re.split(r"(?<=\.) ", text):
            _, tail = sentence.split(" ", 1)
            if asked in passage.gap_questions(lang.code, passage.GAP + " " + tail):
                matches.extend(passage.fills(text, "", " " + tail))
        name, = matches
        return name + "."
    pred, = (p for p in PREDICATES if any(question(lang, p, k) == asked for k in forms(lang, p)))
    actor, = (f.who for f in facts if f.pred == pred)
    return logic.name(lang, actor) + "."
