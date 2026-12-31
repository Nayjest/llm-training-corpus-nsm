"""Read the displayed links and enumerate directions without a generation trace."""
from functools import cache
from itertools import product
import re

from .panel_words import LEX, SYMBOLS


@cache
def patterns(code):
    lang = LEX[code]
    symbol = f"([{lang.get('labels', SYMBOLS)}])"

    def parse(template):
        return re.compile(re.escape(template).replace(r"\{a\}", symbol).replace(r"\{b\}", symbol))

    def alternatives(key):
        return [(parse(t), bit) for pair in lang[key] for bit, t in enumerate(pair)]

    states = {text: (scope, bit) for scope in ("time", "lamp") for pair in lang[scope]
              for bit, text in enumerate(pair)}
    heads = {text: ("time", bit) for pair in lang["phase"] for bit, text in enumerate(pair)}
    heads.update({text: ("lamp", bit) for bit, key in enumerate(("usual", "special")) for text in lang[key]})
    return alternatives("link"), alternatives("pin"), [parse(t) for t in lang["ask"]], states, heads


def solve(code, story, question):
    lang = LEX[code]
    links, pins, queries, states, heads = patterns(code)
    intro, *lines, event = story.splitlines()
    goals = [m[1] for query in queries if (m := query.fullmatch(question))]
    if intro not in lang["intro"] or len(goals) != 1:
        raise ValueError("unrecognized panel or question")
    goal, = goals
    matches = [(m[1], j) for p, j in pins if (m := p.fullmatch(event))]
    if len(matches) != 1:
        raise ValueError("missing observation")
    anchor, known = matches[0]
    scoped = states.get(lines[-1]) if lines else None
    if scoped:
        lines.pop()
        titles = lines[::2]
        required = {(scoped[0], 0), (scoped[0], 1)}
        conditional = [heads.get(t) for t in titles if t not in lang["always"]]
        if len(lines) not in (4, 6) or len(conditional) != 2 or set(conditional) != required:
            raise ValueError("incomplete scope")
    constraints = []
    variables = set()
    active = True
    for i, line in enumerate(lines):
        if scoped and i % 2 == 0:
            active = heads.get(line) == scoped or line in lang["always"]
            continue
        found = [(m[1], m[2], j) for p, j in links if (m := p.fullmatch(line))]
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
