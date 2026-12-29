"""Causal propagation and gaps, using the native predict rules."""
from functools import cache
import re

from nsm.core import predict
from nsm.core.realize import Language
from .world import Family, Trace, f


def draw(rng):
    # More than the release's 14 cells. Strip padding and group reflected rows.
    size = rng.randint(15, 23)
    count = rng.randint(7, 10)
    pivot = rng.randrange(1, size-1)
    occupied = {0, pivot, size-1}
    occupied.update(rng.sample([i for i in range(1, size-1) if i != pivot], count-3))
    cells = tuple(i in occupied for i in range(size))
    pushed = sum(cells[:pivot])
    targets = [i for i in occupied if i != pivot and all(cells[min(i,pivot):max(i,pivot)+1])]
    if not targets:
        return None
    target = sum(cells[:rng.choice(sorted(targets))])

    def fall(forward):
        rec = predict.Record("dominoes", cells=cells, pushed=pushed, forward=forward)
        order = predict.fallen(rec)
        answers = {f("pieces"): count, f("fallen"): len(order), f("standing"): count-len(order),
                   f("last"): predict.LETTERS[order[-1]], f("falls", predict.LETTERS[target]): target in order}
        events = tuple(f("fall", i) for i in order)
        return Trace((f("domino", rec),), events, tuple(tuple(order[:i]) for i in range(len(order)+1)), answers)

    key = min((cells, pivot), (cells[::-1], size-1-pivot))
    return Family(("domino", *key), {"left": fall(False), "right": fall(True)},
                  (("left", "right", "push"),))


@cache
def pushes(code):
    lang = Language.load(code)
    return {predict.push(lang, predict.Record("dominoes", p, pushed=i, forward=right)): (letter, right)
            for p in range(len(lang.names)) for i, letter in enumerate(predict.LETTERS) for right in (False, True)}


def solve(code, story, question):
    from .read import parse
    lang = Language.load(code)
    rule, board, push = story.splitlines()
    letters = board.replace(" ", "").replace(".", "")
    if (rule != lang.fill(lang.predict["dominoes"]["rule"]) or not predict.LETTERS.startswith(letters)
            or not re.fullmatch(r"[A-J.]( [A-J.])*", board) or push not in pushes(code)):
        raise ValueError(story)
    first, right = pushes(code)[push]
    # The affected interval is the uninterrupted prefix up to the nearest gap.
    row = board.replace(" ", "")
    index = row.index(first)
    run = (row[index:] if right else row[index::-1]).split(".")[0]
    q, d, _ = parse(code, ("pieces", "fallen", "standing", "last", "falls"), question, True)
    if q == "falls":
        if d["letter"] not in list(letters):
            raise ValueError(question)
        return lang.answers["yes" if d["letter"] in run else "no"]
    value = {"pieces": len(letters), "fallen": len(run), "standing": len(letters)-len(run), "last": run[-1]}
    return str(value[q]) + "."
