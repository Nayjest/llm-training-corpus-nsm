"""Recover facts and requests from user turns alone. Never inspect a generation trace."""
from functools import cache
import re
from string import Formatter

from nsm.core.realize import Language
from .words import CODES, normalize, spelling, words

OPEN = ("stock", "trains", "list", "series", "cycle", "week", "route")
META = {"places", "endpoints", "words", "days", "goods", "languages", "clarify", "which", *OPEN, "give_m", "give_f"}
NUMERIC = set("xyzuvn")


@cache
def grammar(code, keys):
    result = []
    for key in keys:
        for form in words(code)[key]:
            parts = []
            for literal, slot, *_ in Formatter().parse(spelling(code, form)):
                parts.append(re.escape(literal))
                if slot:
                    pattern = r"\d+" if slot in NUMERIC else r".+?"
                    parts.append(f"(?P<{slot}>{pattern})")
            result.append((key, re.compile("".join(parts)), normalize(form)))
    return sorted(result, key=lambda rule: ("slot" in rule[2], -len(rule[2])))


def parse(code, keys, line):
    text = spelling(code, line)
    for key, pattern, frame in grammar(code, keys):
        match = pattern.fullmatch(text)
        if match:
            return key, match.groupdict(), frame
    raise ValueError(f"Unknown dialogue line {code}: {line}")


def opening(code, line):
    # A transfer ends with its own sentence. The stock may itself have two sentences.
    stock, _, change = line[:-1].rpartition(". ")
    if stock:
        try:
            key, fields, frame = parse(code, ("stock",), stock + ".")
        except ValueError:
            return parse(code, OPEN, line)
        _, move, verb = parse(code, ("give_m", "give_f"), change + ".")
        return key, {**fields, **move}, frame + " / " + verb
    return parse(code, OPEN, line)


def actors(code, fields, prefix):
    forms = {prefix: "name", prefix+"g": "gen", prefix+"o": "obj"}
    found = [n for n in Language.load(code).names if all(
        n[form] == fields[k] for k, form in forms.items() if k in fields)]
    if len(found) != 1:
        raise ValueError(f"Cannot identify {prefix} from {fields}")
    return found[0]


def accounts(code, f, questions):
    pair = [actors(code, f, k) for k in ("a", "b")]
    start = {p["name"]: int(f[k]) for p, k in zip(pair, "xy")}
    giver, = [p for p in start if p == f["giver"]]
    recipient, = [p for p in pair if p["name"] != giver]
    if f.get("to", recipient["dat"]) != recipient["dat"] or f.get("receiver", recipient["name"]) != recipient["name"]:
        raise ValueError("Wrong recipient")
    receiver = recipient["name"]
    quantity = int(f["z"])
    end = start.copy()
    end[giver] -= quantity
    end[receiver] += quantity
    facts = dict(donor=giver, recipient=receiver, moved=quantity, total=sum(end.values()),
                 richer=max(end, key=end.get))
    active = None
    state = end
    pending = False
    for key, q in questions:
        if key == "resolve" and not pending:
            raise ValueError("A bare name needs a clarification question")
        pending = False
        if key in facts:
            yield str(facts[key]) + "."
            continue
        if key == "vague":
            pending = True
            yield words(code)["clarify"][0]
            continue
        if key.startswith("other_"):
            options = [p["name"] for p in pair if p["gender"] == key[-1]]
            if len(options) > 1:
                a, b = pair
                pending = True
                yield words(code)["which"][0].format(a=a["name"], b=b["name"], ao=a["obj"], bo=b["obj"])
                continue
            active, = options
        elif key in ("now", "then", "other", "fix", "resolve"):
            active = actors(code, q, "p")["name"]
            if active not in start:
                raise ValueError("Unknown person in this scene")
        elif key in ("flip", "instead", "zero_m", "zero_f"):
            # Undo the original payment by booking the difference against the current balances.
            change = -2 * quantity if key == "flip" else int(q.get("n", 0)) - quantity
            yield str(end[active] + (change if active == receiver else -change)) + "."
            continue
        elif key not in ("before", "after"):
            raise ValueError(key)
        if key in ("then", "before"):
            state = start
        if key in ("now", "after"):
            state = end
        yield str(state[active]) + "."


def timetable(f, questions):
    column = None
    for key, _ in questions:
        if key[:-1] in ("stops", "duration"):
            column = "uv" if key.startswith("stops") else "xy"
        elif key[:-1] not in ("train", "repair"):
            raise ValueError(key)
        yield f[column[int(key[-1])-1]] + "."


def strings(code, mode, f, questions):
    dictionary = words(code)
    vocab = "places" if mode == "route" else "words"
    endpoints = False
    items = f.get("items", "").split(", ")
    if mode == "week":
        items = dictionary["days"]
        at = items.index(f["day"]) + 1
    elif mode == "series":
        nums = list(map(int, items))
        step, = set(b-a for a, b in zip(nums, nums[1:]))
        at = len(nums)
    else:
        at = 0
        if len(set(items)) != len(items) or not set(items) <= set(dictionary[vocab]):
            raise ValueError(items)
    last = []
    for key, q in questions:
        language = code
        if key == "ends":
            last = [items[0], items[-1]]
            endpoints = True
        elif key in ("reverse", "return"):
            last = last[::-1]
        elif key == "translate":
            name, = q.values()
            dest, = [c for c, label in zip(CODES, dictionary["languages"]) if label.casefold() == name.casefold()]
            language = dest
            translation = dict(zip(dictionary[vocab], words(dest)[vocab], strict=True))
            last = [translation[s] for s in last]
        else:
            if key == "tomorrow":
                n = 1
            elif key[:-1] in ("first", "more", "take", "step", "visit", "next"):
                n = int(key[-1])
            else:
                raise ValueError(key)
            last = []
            for i in range(at, at+n):
                if mode == "series":
                    last.append(str(nums[0] + i*step))
                elif mode in ("list", "route"):
                    last.append(items[i])
                else:
                    last.append(items[i % len(items)])
            at += n
        if endpoints:
            yield words(language)["endpoints"][0].format(start=last[0], end=last[1])
        else:
            text = ", ".join(last)
            yield text[:1].upper() + text[1:] + "."


@cache
def requests(code, mode):
    if mode == "stock":
        prefixes = ("now", "then", "total", "moved", "richer", "donor", "recipient", "other",
                    "fix", "vague", "resolve", "before", "after", "zero", "instead", "flip")
    elif mode == "trains":
        prefixes = ("train", "repair", "duration", "stops")
    elif mode == "route":
        prefixes = ("visit", "next", "ends", "return", "translate")
    elif mode == "list":
        prefixes = ("first", "more", "translate", "reverse")
    else:
        prefixes = ("step", "take", "tomorrow")
    return tuple(k for k in words(code) if k not in META and k.startswith((*prefixes, "recall")))


def read(code, prompts):
    a, b = prompts[0].split("\n")
    try:
        mode, f, template = opening(code, a)
        first, order = b, "facts"
    except ValueError:
        mode, f, template = opening(code, b)
        first, order = a, "question"
    keys = requests(code, mode)
    frames = [order, template]
    questions = []
    recall = None
    for line in (first, *prompts[1:]):
        key, slots, frame = parse(code, keys, line)
        frames.append(frame)
        if key.startswith("recall"):
            recall = int(key[-1])-1
        else:
            questions.append((key, slots))
    if mode == "stock":
        replies = list(accounts(code, f, questions))
    elif mode == "trains":
        replies = list(timetable(f, questions))
    else:
        replies = list(strings(code, mode, f, questions))
    if recall is not None:
        replies.append(replies[recall])
    return replies, tuple(frames)


def answers(code, prompts):
    return read(code, prompts)[0]
