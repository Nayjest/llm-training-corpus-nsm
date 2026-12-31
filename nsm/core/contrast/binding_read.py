"""Recover roles from inflected names in the visible lines and question."""
from nsm.core.dialogue.words import spelling
from nsm.core.realize import Language
from .read import parse, rules
from .surface import words

QUESTIONS = tuple("bind_"+k for k in (
    "rank", "am", "pm", "giver", "recipient", "earlier_runner", "later_runner",
    "operation", "chair", "scribe", "row1", "row2"))
STARTS = tuple("bind_"+k for k in (
    "roster", "morning", "evening", "gives", "gets", "ahead", "behind", "double", "half", "aliases", "reversed"))


def recognizes(code, question):
    question = spelling(code, question)
    return any(pattern.fullmatch(question) for _, _, _, pattern in rules(code, QUESTIONS))


def solve(code, story, question):
    def read(line, keys):
        # Undo elision before a name for the template matcher. Check the
        # surface form too, so both a missing and a spurious elision fail.
        if keys is STARTS and (elision := words(code).get("bind_elision")):
            short, full = elision
            expanded = line.replace(short, full+" ")
            if Language.load(code).fill(expanded) != line:
                raise ValueError("invalid elision")
            line = expanded
        key, slots, _ = parse(code, keys, spelling(code, line), True)
        if "b" in slots and slots["a"] == slots["b"]:
            raise ValueError("two different people required")
        return key, slots

    query, request = read(question, QUESTIONS)
    first, *rest = story.split("\n")
    kind, names = read(first, STARTS)
    a, b = names["a"], names["b"]
    if kind == "bind_roster" and rest:
        read(rest.pop(0), ("bind_aside",))
    answers = {}
    if kind == "bind_roster":
        answers["bind_rank"] = (a, b).index(request.get("a")) + 1
    elif kind in ("bind_morning", "bind_evening", "bind_aliases", "bind_reversed"):
        if not rest:
            raise ValueError("second line required")
        keys = {"bind_morning": ("bind_evening",), "bind_evening": ("bind_morning",)}.get(
            kind, ("bind_meeting", "bind_minutes"))
        _, other = read(rest.pop(0), keys)
        c, d = other["a"], other["b"]
        if {c, d} != {a, b}:
            raise ValueError("different participants")
        if kind in ("bind_morning", "bind_evening"):
            who = request.get("a")
            x, y = (a, b).index(who)+1, (c, d).index(who)+1
            answers = {"bind_row1": x, "bind_row2": y}
            answers["bind_am"], answers["bind_pm"] = (x, y) if kind == "bind_morning" else (y, x)
        else:
            codes = dict(zip((a, b), words(code).get("bind_codes", "AB"), strict=True))
            answers = {"bind_chair": codes[c], "bind_scribe": codes[d]}
    elif kind in ("bind_gives", "bind_gets"):
        giver, receiver = (a, b) if kind == "bind_gives" else (b, a)
        answers = {"bind_giver": giver, "bind_recipient": receiver}
    elif kind in ("bind_ahead", "bind_behind"):
        early, late = (a, b) if kind == "bind_ahead" else (b, a)
        answers = {"bind_earlier_runner": early, "bind_later_runner": late}
    elif kind in ("bind_half", "bind_double"):
        known = request.get("a")
        if known not in (a, b):
            raise ValueError("unknown card holder")
        # Starting from the larger count requires the inverse operation.
        larger = a if kind == "bind_double" else b
        answers["bind_operation"] = "÷2" if known == larger else "×2"
    if rest or query not in answers:
        raise ValueError("unexpected line or question")
    return f"{answers[query]}."
