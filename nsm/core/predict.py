"""Prediction records: what will happen next in a scene, found by running it.

    Доміно стоять у ряд, кожне у своїй клітинці; крапка — порожня клітинка. Доміно, що падає, збиває доміно в сусідній клітинці в той бік, куди падає; через порожню клітинку падіння не переходить.
    A B . C D E F . G H
    Оля штовхнула доміно D праворуч.
    > Скільки доміно впаде?
    < Три.
    > Чи впаде доміно C?
    < Ні.
    > Яке доміно впаде останнім?
    < Доміно F.

A scene and the rule it runs by, then what it comes to. Each answer is
found by running the scene step by step, as it would go: a domino falls
and the next one falls a moment later; gears pass a turn on, one to the
next; a snail climbs by day and slides by night; a lamp changes colour
minute by minute. A test finds every answer again another way, without
running: the dominoes as the run of them next to each other, the gears
by the parity of the way from one to another, the snail and the lamp by
arithmetic. The kinds:

- `dominoes`: a row of six to nine dominoes in ten to fourteen cells,
  one pushed to the right or to the left; how many fall or stay
  standing, whether one falls, which falls last.
- `gears`: four to six gears, each meshed with another; one turned
  clockwise or the other way; which way one turns, whether two turn
  the same way, whether they turn at all: a ring of an odd number of
  gears jams (half the records).
- `climb`: a snail climbs a wall by day and slides down by night, and
  stays once at the top; how many days it needs, how high it is after
  so many days and nights, whether it gets there in so many days.
- `cycle`: a lamp shines two to four colours in turn, each so many
  minutes, then again from the first; one has just come on; the colour
  in so many minutes, whether it is one colour then, in how many
  minutes another comes on first.

Numbers stay within ten, said with the language's numerals; a question
never asks of the moment a lamp changes colour.

The grammar's `predict` section says it, a part for each kind: rules,
scenes, the questions and answers; `ways` (right and left, clockwise
and back), `colors`, `nouns` (meter, day, night, minute) counted with
the numerals, the case a slot takes written in it: `{h:nom}`, `{t:obj}`.
"""

from __future__ import annotations

import functools
import random
import re
from collections import Counter
from dataclasses import dataclass

from nsm.core.names import PEOPLE, gender, person
from nsm.core.realize import Language, capitalized
from nsm.core import draws

KINDS = ("dominoes", "gears", "climb", "cycle")
# records of each kind: a snail climbs about 60 walls within ten in two
# days or more, so `climb` stays at 60
RECORDS = {"dominoes": 240, "gears": 120, "climb": 60, "cycle": 120}
LETTERS = "ABCDEFGHIJ"
COLORS = ("red", "green", "blue", "yellow")
MOST = 10                 # the largest number a record says
NOUNS = {"h": "meter", "up": "meter", "down": "meter", "m": "meter", "days": "day",
         "nights": "night", "t": "minute"}
SLOT = re.compile(r"\{(\w+):(\w+)\}")


@dataclass(frozen=True, slots=True)
class Question:
    kind: str             # dominoes: fallen, standing, falls, last; gears: way, same, turns;
                          # climb: days, height, within; cycle: color, shines, until
    a: int = -1           # a domino or a gear (by order); days; minutes
    b: int = -1           # gears `same`: the other gear; cycle: a color (by place in COLORS)


@dataclass(frozen=True, slots=True)
class Record:
    kind: str
    person: int = -1                              # dominoes, gears: who pushes or turns
    cells: tuple[bool, ...] = ()                  # dominoes: True where a domino stands
    pushed: int = -1                              # dominoes, gears: which one (by order)
    forward: bool = True                          # dominoes: to the right; gears: clockwise
    meshes: tuple[tuple[int, int], ...] = ()      # gears: pairs, in the order said
    height: int = 0                               # climb: the wall
    up: int = 0                                   # climb: by day
    down: int = 0                                 # climb: by night
    phases: tuple[tuple[int, int], ...] = ()      # cycle: (color, minutes) in turn
    start: int = 0                                # cycle: the phase that has just begun
    questions: tuple[Question, ...] = ()

    @property
    def gears(self) -> int:
        return 1 + max(max(m) for m in self.meshes)

    @property
    def gender(self) -> str:
        return gender(self.person)


# --- running the scene ------------------------------------------------------

def fallen(r: Record) -> list[int]:
    """The dominoes in the order they fall: the pushed one, then each
    moment the one next to the last that fell, in the way it falls."""
    where = [i for i, stands in enumerate(r.cells) if stands]
    cell, step, out = where[r.pushed], 1 if r.forward else -1, []
    while 0 <= cell < len(r.cells) and r.cells[cell]:
        out.append(where.index(cell))
        cell += step
    return out


def turning(r: Record) -> dict[int, bool] | None:
    """Clockwise or not for each gear, passed on mesh by mesh from the
    one turned; None where a gear would turn both ways (they jam)."""
    way = {r.pushed: r.forward}
    todo = [r.pushed]
    while todo:
        g = todo.pop(0)
        for a, b in r.meshes:
            if g in (a, b):
                other = b if g == a else a
                if other not in way:
                    way[other] = not way[g]
                    todo.append(other)
                elif way[other] == way[g]:
                    return None
    return way


def climbed(r: Record) -> list[int]:
    """How high the snail is after each night, day by day, up to the
    day it reaches the top (that last entry is the top)."""
    out, at = [], 0
    while True:
        at += r.up
        if at >= r.height:
            return out + [r.height]
        at -= r.down
        out.append(at)


def shining(r: Record, t: int) -> int | None:
    """The color in t minutes, minute by minute from the phase that has
    just begun; None at the moment one phase gives way to the next."""
    phase, left = r.start, r.phases[r.start][1]
    for _ in range(t):
        left -= 1
        if left == 0:
            phase = (phase + 1) % len(r.phases)
            left = r.phases[phase][1]
    return None if left == r.phases[phase][1] and t else r.phases[phase][0]


def until(r: Record, color: int) -> int:
    """In how many minutes the color first comes on."""
    t, phase = 0, r.start
    while True:
        t += r.phases[phase][1]
        phase = (phase + 1) % len(r.phases)
        if r.phases[phase][0] == color:
            return t


def answer(r: Record, q: Question):
    """A number, True or False, a domino, a way (True: clockwise, None:
    jammed) or a color."""
    if r.kind == "dominoes":
        fell = fallen(r)
        return {"fallen": len(fell), "standing": sum(r.cells) - len(fell),
                "falls": q.a in fell, "last": fell[-1]}[q.kind]
    if r.kind == "gears":
        way = turning(r)
        if q.kind == "turns":
            return way is not None
        if q.kind == "way":
            return None if way is None else way[q.a]
        return way[q.a] == way[q.b]
    if r.kind == "climb":
        heights = climbed(r)
        return {"days": len(heights), "height": heights[min(q.a, len(heights)) - 1],
                "within": len(heights) <= q.a}[q.kind]
    if q.kind == "color":
        return shining(r, q.a)
    if q.kind == "shines":
        return shining(r, q.a) == q.b
    return until(r, q.b)


# --- drawing a record ---------------------------------------------------------

def _least(rng: random.Random, sides: dict, given: Counter):
    """Of the sides a question can take here, one given least so far,
    and one of those on it."""
    least = min(given[s] for s in sides if sides[s])
    side = rng.choice(sorted((s for s in sides if sides[s] and given[s] == least), key=str))
    given[side] += 1
    return side, rng.choice(sides[side])


def _dominoes(rng: random.Random, i: int, given: Counter, seen: set) -> Record:
    while True:
        size = rng.randint(10, 14)
        many = rng.randint(6, min(9, size - 2))
        cells = [True] * many + [False] * (size - many)
        rng.shuffle(cells)
        r = Record("dominoes", rng.randrange(PEOPLE), tuple(cells), rng.randrange(many),
                   rng.random() < 0.5)
        fell = fallen(r)
        if 2 <= len(fell) < many and (r.cells, r.pushed, r.forward) not in seen:
            break                       # one at least knocked down, one left standing
    seen.add((r.cells, r.pushed, r.forward))
    sides = {True: [d for d in fell if d != r.pushed],
             False: [d for d in range(many) if d not in fell]}
    _, x = _least(rng, sides, given)
    asked = (Question("fallen" if i % 2 == 0 else "standing"), Question("falls", x), Question("last"))
    return Record(**{**_fields(r), "questions": asked})


def _rings(n: int, odd: bool, rng: random.Random) -> list[tuple[int, int]]:
    """n gears meshed in a tree, with one more mesh that closes a ring of
    an odd number of gears (jammed) or none or an even ring."""
    while True:
        parent = {g: rng.randrange(g) for g in range(1, n)}
        meshes = [(parent[g], g) for g in range(1, n)]
        if not odd and rng.random() < 0.5:
            return meshes
        depth = {0: 0}
        for g in range(1, n):
            depth[g] = depth[parent[g]] + 1
        pairs = [(a, b) for a in range(n) for b in range(a + 1, n)
                 if (a, b) not in meshes and ((depth[a] + depth[b]) % 2 == 0) == odd]
        if pairs:
            return meshes + [rng.choice(pairs)]


def _gears(rng: random.Random, i: int, given: Counter, seen: set) -> Record:
    jam = i % 2 == 1
    while True:
        n = rng.randint(4, 6)
        names = list(range(n))
        rng.shuffle(names)                        # the letters do not follow the tree
        meshes = [tuple(rng.sample((names[a], names[b]), 2)) for a, b in _rings(n, jam, rng)]
        rng.shuffle(meshes)
        r = Record("gears", rng.randrange(PEOPLE), pushed=rng.randrange(n),
                   forward=rng.random() < 0.5, meshes=tuple(meshes))
        key = (frozenset(frozenset(m) for m in meshes), r.pushed, r.forward)
        if key not in seen:
            break
    seen.add(key)
    way = turning(r)
    assert (way is None) == jam
    others = [g for g in range(n) if g != r.pushed]
    if jam:
        asked = (Question("way", rng.choice(others)), Question("turns"))
    else:
        _, x = _least(rng, {w: [g for g in others if way[g] == w] for w in (True, False)},
                      given)
        pairs = [(a, b) for a in range(n) for b in range(n) if a < b]
        rng.shuffle(pairs)
        _, (a, b) = _least(rng, {s: [(a, b) for a, b in pairs if (way[a] == way[b]) == (s == "same")]
                                 for s in ("same", "other")}, given)
        asked = (Question("way", x), Question("same", a, b), Question("turns"))
    return Record(**{**_fields(r), "questions": asked})


@functools.cache
def walls() -> tuple[tuple[int, int, int], ...]:
    """The walls a snail climbs, (height, up, down): every one within ten
    that takes three days or more, then of those it climbs in two days as
    many as `RECORDS` wants, in a drawn order."""
    every = [(h, up, down) for up in range(2, 7) for down in range(1, up)
             for h in range(up + 1, MOST + 1)]
    days = {w: len(climbed(Record("climb", height=w[0], up=w[1], down=w[2]))) for w in every}
    rng = draws.rng("predict:walls")
    long = [w for w in every if 3 <= days[w] <= MOST]
    short = [w for w in every if days[w] == 2]
    out = long + rng.sample(short, RECORDS["climb"] - len(long))
    rng.shuffle(out)
    return tuple(out)


def _climb(rng: random.Random, i: int, given: Counter, seen: set) -> Record:
    height, up, down = walls()[i]
    r = Record("climb", height=height, up=up, down=down)
    days = len(climbed(r))
    k = rng.randint(1, days - 1)
    side, n = _least(rng, {True: list(range(days, MOST + 1)), False: list(range(1, days))}, given)
    return Record(**{**_fields(r), "questions": (Question("days"), Question("height", k),
                                                  Question("within", n))})


def _cycle(rng: random.Random, i: int, given: Counter, seen: set) -> Record:
    while True:
        colors = rng.sample(range(len(COLORS)), rng.randint(2, 4))
        phases = tuple((c, rng.randint(1, 4)) for c in colors)
        r = Record("cycle", phases=phases, start=rng.randrange(len(phases)))
        inside = [t for t in range(1, MOST + 1) if shining(r, t) is not None]
        if (sum(m for _, m in phases) < MOST and len({shining(r, t) for t in inside}) >= 2
                and (phases, r.start) not in seen):
            break                       # a minute inside a phase of two colors at least
    seen.add((phases, r.start))
    t = rng.choice(inside)
    pairs = [(u, c) for u in inside for c, _ in phases]
    side, (u, c) = _least(rng, {s: [(u, c) for u, c in pairs if (shining(r, u) == c) == (s == "yes")]
                                for s in ("yes", "no")}, given)
    other = rng.choice([c for c, _ in phases if c != phases[r.start][0]])
    return Record(**{**_fields(r), "questions": (Question("color", t), Question("shines", u, c),
                                                  Question("until", b=other))})


def _fields(r: Record) -> dict:
    return {name: getattr(r, name) for name in Record.__slots__}


@functools.cache
def made() -> tuple[Record, ...]:
    """`RECORDS` of each kind, no scene twice; the answers a question can
    take come in turn."""
    draw = {"dominoes": _dominoes, "gears": _gears, "climb": _climb, "cycle": _cycle}
    out = []
    for kind in KINDS:
        given, seen = Counter(), set()
        out += [draw[kind](draws.rng(f"predict:{kind}:{i}"), i, given, seen)
                for i in range(RECORDS[kind])]
    return tuple(out)


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made()]


# --- the text ---------------------------------------------------------------

def counted(lang: Language, frame: str, **numbers: int) -> str:
    """A frame with its numbers counted: «{h:nom}» → «десять метрів»."""
    nouns = lang.predict["nouns"]
    return SLOT.sub(lambda m: lang.counted_word(nouns[NOUNS[m.group(1)]], m.group(2),
                                                numbers[m.group(1)]), frame)


def numeral(lang: Language, kind: str, n: int) -> str:
    """«Три.», «Одне.»: a number of the kind's noun alone."""
    return capitalized(lang.numeral(n, lang.predict[kind]["gender"], "nom")) + "."


def _color(lang: Language, frame: str, color: int) -> str:
    form = lang.predict["cycle"]["colors"][COLORS[color]]
    return frame.replace("{color}", form)


def drawn(r: Record) -> str:
    """The row: a letter for each domino, a dot for an empty cell."""
    letters = iter(LETTERS)
    return " ".join(next(letters) if stands else "." for stands in r.cells)


def push(lang: Language, r: Record) -> str:
    """«Оля штовхнула доміно D праворуч.»"""
    g = lang.predict["dominoes"]
    way = g["ways"]["right" if r.forward else "left"]
    return lang.fill(g["push"][r.gender].format(a=person(lang, r.person), x=LETTERS[r.pushed],
                                                way=way))


def mesh(lang: Language, a: int, b: int) -> str:
    """«Шестерня A зачеплена із шестернею B.»"""
    return lang.fill(lang.predict["gears"]["mesh"].format(x=LETTERS[a], y=LETTERS[b]))


def turn(lang: Language, r: Record) -> str:
    """«Оля пробує повернути шестерню A за годинниковою стрілкою.»"""
    g = lang.predict["gears"]
    way = g["ways"]["cw" if r.forward else "ccw"]
    return lang.fill(g["turn"][r.gender].format(a=person(lang, r.person), x=LETTERS[r.pushed],
                                                way=way))


def wall(lang: Language, r: Record) -> str:
    """The snail's wall, its day and its night, as one line."""
    return lang.fill(counted(lang, lang.predict["climb"]["scene"], h=r.height, up=r.up,
                             down=r.down))


def phase(lang: Language, first: bool, color: int, minutes: int) -> str:
    """«Лампа світить червоним дві хвилини», «потім зеленим одну хвилину»."""
    g = lang.predict["cycle"]
    return lang.fill(counted(lang, _color(lang, g["first" if first else "then"], color),
                             t=minutes))


def lit(lang: Language, color: int) -> str:
    """«Щойно вона засвітилася червоним.»"""
    return lang.fill(_color(lang, lang.predict["cycle"]["start"], color))


def opening(lang: Language, r: Record) -> list[str]:
    g = lang.predict[r.kind]
    if r.kind == "dominoes":
        return [lang.fill(g["rule"]), drawn(r), push(lang, r)]
    if r.kind == "gears":
        said = [mesh(lang, a, b) for a, b in r.meshes] + [turn(lang, r)]
        return [lang.fill(g["rule"]), lang.fill(" ".join(said))]
    if r.kind == "climb":
        return [wall(lang, r)]
    parts = [phase(lang, i == 0, c, m) for i, (c, m) in enumerate(r.phases)]
    said = ", ".join(parts + [lang.fill(g["again"])])
    return [lang.fill(f"{said} {lit(lang, r.phases[r.start][0])}")]


def ask(lang: Language, r: Record, q: Question) -> str:
    g = lang.predict[r.kind]
    frame = g[q.kind]
    if r.kind == "dominoes":
        return lang.fill(frame.format(x=LETTERS[q.a] if q.a >= 0 else ""))
    if r.kind == "gears":
        return lang.fill(frame.format(x=LETTERS[q.a] if q.a >= 0 else "",
                                      y=LETTERS[q.b] if q.b >= 0 else ""))
    if r.kind == "climb":
        return lang.fill(counted(lang, frame, days=q.a, nights=q.a))
    if q.b >= 0:
        frame = _color(lang, frame, q.b)
    return lang.fill(counted(lang, frame, t=q.a))


def said(lang: Language, r: Record, q: Question, value) -> str:
    g = lang.predict[r.kind]
    if isinstance(value, bool) and q.kind not in ("way",):
        return lang.answers["yes" if value else "no"]
    if r.kind == "dominoes":
        if q.kind == "last":
            return g["last_answer"].format(x=LETTERS[value])
        return numeral(lang, "dominoes", value)
    if r.kind == "gears":
        return g["jammed"] if value is None else capitalized(g["ways"]["cw" if value else "ccw"]) + "."
    if r.kind == "climb":
        return lang.fill(capitalized(counted(lang, g[f"{q.kind}_answer"], days=value, m=value)))
    if q.kind == "color":
        return capitalized(lang.fill(_color(lang, "{color}", value))) + "."
    return lang.fill(capitalized(counted(lang, g["until_answer"], t=value)))


def render(lang: Language, r: Record) -> str:
    out = opening(lang, r)
    for q in r.questions:
        out.append(f"> {ask(lang, r, q)}")
        out.append(f"< {said(lang, r, q, answer(r, q))}")
    return "\n".join(out)
