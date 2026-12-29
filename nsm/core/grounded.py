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

# Reading and sleeping stay outside the fresh stream (F40). The extra
# predicates have only positive singular forms, for these questions alone.
EXTRA = ("bike", "stamps", "chess", "tomatoes", "bread", "library", "pottery", "swim", "birds")
PREDICATES = tuple(p for p in logic.PREDICATES if p not in ("read", "sleep")) + EXTRA


def forms(lang: Language, pred: str) -> list[int]:
    """Keep the name in the nominative and the predicate joinable to another."""
    if not lang.logic["predicates"].get(pred, {}).get("sg"):
        return []
    return [i for i in range(logic.count(lang, pred))
            if not logic.own(lang, logic.Fact(0, pred, True, i))]


def question(lang: Language, pred: str, form: int) -> str:
    return lang.fill(lang.form["who"].format(p=logic.words(lang, pred, form)["sg"]))


def distinct(lang: Language, pred: str) -> list[int]:
    """Keep one joinable form per distinct question as the reader sees it."""
    return list({question(lang, pred, i): i for i in forms(lang, pred)}.values())


def topics(lang: Language, rng: random.Random, count: int):
    """Keep facts distinct within a scene. Exhaust unused supporting
    predicates before reusing one across scenes in a reduced grammar."""
    usable = [p for p in PREDICATES if forms(lang, p)]
    targets = [p for p in usable if len(distinct(lang, p)) >= 2]
    if len(targets) < count or len(usable) < 4:
        raise ValueError(f"{lang.code}: need four facts including {count} with distinct wordings")
    focus = rng.sample(targets, count)
    rest = [p for p in usable if p not in focus]
    rng.shuffle(rest)
    scenes = []
    for pred in focus:
        others, rest = rest[:3], rest[3:]
        if len(others) < 3:
            pool = [p for p in usable if p != pred and p not in others]
            others.extend(rng.sample(pool, 3 - len(others)))
        scenes.append((pred, *others))
    return scenes


def gap_forms(lang: Language, pred: str, position: str) -> list[int]:
    """Prefer a wording that can supply a long enough word in this position."""
    options = []
    for i in distinct(lang, pred):
        words = re.findall(passage.WORD_PATTERN, logic.words(lang, pred, i)["sg"])
        if position == "last":
            words = words[-1:]
        if position == "first" or any(len(w) >= passage.LETTERS for w in words):
            options.append(i)
    return options


def gap(sentence: str, position: str, focus: str, first: bool, rng: random.Random) -> tuple[str, str]:
    """Prefer the requested position, then a word of the focal fact or the name."""
    words = list(re.finditer(passage.WORD_PATTERN, sentence))
    size = len(re.findall(passage.WORD_PATTERN, focus))
    focal = words[1:1 + size] if first else words[-size:]
    wanted = {"first": words[:1], "middle": focal if first else focal[:-1], "last": words[-1:]}
    for pool in (wanted[position], focal, words[:1], words):
        eligible = [w for w in pool if len(w.group()) >= passage.LETTERS]
        if eligible:
            missing = rng.choice(eligible)
            return sentence[:missing.start()] + passage.GAP + sentence[missing.end():], missing.group()
    raise ValueError("no word long enough for a gap")


def family(lang: Language, people: tuple[int, int], side: int, rng: random.Random,
           *, topic=None, position=None):
    """Ask about both people. Rephrase a question and, separately, a fact."""
    def fact(who, pred):
        return logic.Fact(who, pred, True, rng.choice(forms(lang, pred)))

    pred, left, right, extra = topic or topics(lang, rng, 1)[0]
    position = position or rng.choice(("first", "middle", "last"))
    variants = distinct(lang, pred)
    if len(variants) < 2:
        raise ValueError(f"{lang.code}: {pred} needs two distinct wordings")
    original = rng.choice(gap_forms(lang, pred, position) or variants)
    variants.remove(original)
    alternate = rng.choice(variants)
    anchors = (fact(0, left), fact(1, right))
    target = logic.Fact(side, pred, True, original)
    other = anchors[1 - side]
    changed = replace(target, who=other.who)
    detail = fact(other.who, extra)
    focus_words = logic.words(lang, pred, original)["sg"]
    # Put the focal clause first if only its last word is long enough
    # for an interior gap (e.g. "has a job at a library").
    interior = re.findall(passage.WORD_PATTERN, focus_words)[:-1]
    need_first = position == "middle" and not any(len(w) >= passage.LETTERS for w in interior)
    first = need_first or (position != "last" and rng.choice((True, False)))

    def scene(focus, added=()):
        facts = ((focus,) + anchors if first else anchors + (focus,)) + added
        # Preserve the order of the people even when their first fact moves.
        return logic.Record("form", False, people, (), tuple(sorted(facts, key=lambda f: f.who)))

    base, moved = scene(target), scene(changed)
    ask = question(lang, pred, target.form)
    suffix = rng.choice(["", *lang.choices["name"]])

    def exchange(task, record, asked, wording):
        who, = (f.who for f in record.facts if f.pred == asked and f.yes)
        answer = logic.name(lang, people[who])
        sentences = [lang.fill(s) for s in logic.facts_said(lang, record, record.facts)]
        if task == "fact_gap":
            span, answer = gap(sentences[who], position, focus_words, first, rng)
            wording = rng.choice(passage.gap_questions(lang.code, span))
        elif suffix:
            wording += "\n" + suffix
        return task, " ".join(sentences) + "\n" + wording, answer + "."

    retold = scene(replace(target, form=alternate))
    ask_other = question(lang, other.pred, other.form)
    kept = anchors[side]
    return [
        exchange("fact_gap", base, pred, ""),
        exchange("fact_open", base, pred, ask),
        exchange("fact_other", base, other.pred, ask_other),
        exchange("fact_reword", base, pred, question(lang, pred, alternate)),
        exchange("fact_retold", retold, pred, ask),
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
        left, right = passage.wordings()[lang.code]["quote"]
        span = asked.partition(left)[2].rpartition(right)[0]
        if asked not in passage.gap_questions(lang.code, span):
            raise ValueError("unknown gap question")
        before, after = span.split(passage.GAP)
        word, = passage.fills(text, before, after)
        if before + word + after not in re.split(r"(?<=\.) ", text):
            raise ValueError("expected one complete sentence")
        return word + "."
    pred, = (p for p in PREDICATES if any(question(lang, p, k) == asked for k in forms(lang, p)))
    actor, = (f.who for f in facts if f.pred == pred)
    return logic.name(lang, actor) + "."
