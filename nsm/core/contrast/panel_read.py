"""Read the displayed links and enumerate directions without a generation trace."""
from functools import cache
from itertools import product
import json
from pathlib import Path
import re

SYMBOLS = "ABCDEFGHJKLMNPRSTUVWXYZ"
LEX = json.loads(Path(__file__).with_name("panels.json").read_text("utf-8"))


@cache
def patterns(code):
    def parse(template):
        symbol = f"([{SYMBOLS}])"
        return re.compile(re.escape(template).replace(r"\{a\}", symbol).replace(r"\{b\}", symbol))

    lang = LEX[code]
    return [parse(t) for t in lang["link"]], [parse(t) for t in lang["pin"]], parse(lang["ask"])


def solve(code, story, question):
    lang = LEX[code]
    links, pins, query = patterns(code)
    intro, *lines, event = story.splitlines()
    if intro != lang["intro"] or not (m := query.fullmatch(question)):
        raise ValueError("unrecognized panel or question")
    goal = m[1]
    matches = [(m[1], j) for j, p in enumerate(pins) if (m := p.fullmatch(event))]
    if len(matches) != 1:
        raise ValueError("missing observation")
    anchor, known = matches[0]
    scoped = None
    for condition, heads in [("time", lang["phase"]), ("lamp", [lang["usual"], lang["special"]])]:
        if lines and lines[-1] in lang[condition]:
            titles = lines[:-1:2]
            expected = heads + ([lang["always"]] if len(lines) == 7 else [])
            if len(lines) not in (5, 7) or set(titles) != set(expected):
                raise ValueError("incomplete scope")
            scoped = heads[lang[condition].index(lines.pop())]
            break
    constraints = []
    variables = set()
    active = True
    for i, line in enumerate(lines):
        if scoped and i % 2 == 0:
            active = line in (scoped, lang["always"])
            continue
        found = [(m[1], m[2], j) for j, p in enumerate(links) if (m := p.fullmatch(line))]
        if len(found) != 1:
            raise ValueError("unknown rule")
        a, b, different = found[0]
        if a == b:
            raise ValueError("identical endpoints")
        if active:
            variables.update((a, b))
            constraints.append((a, b, different))
    if not {anchor, goal} <= variables or len(variables) > 5:
        raise ValueError("missing or excessive arrows")
    possible = set()
    for vals in product((0, 1), repeat=len(variables)):
        world = dict(zip(sorted(variables), vals, strict=True))
        if world[anchor] == known and all((world[a] != world[b]) == d for a, b, d in constraints):
            possible.add(world[goal])
    if not possible:
        raise ValueError("contradictory arrows")
    return lang["answers"][possible.pop() if len(possible) == 1 else 2]
