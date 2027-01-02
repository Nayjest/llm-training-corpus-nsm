"""Grid records: points on a grid with Cartesian coordinates.

    На сітці позначено точки A(1; 4), B(4; 4) і C(4; 1). Перше число
    точки — скільки кроків від нуля праворуч, друге — скільки кроків
    угору.
    > Яка точка вище: B чи C?
    < B.
    > Скільки кроків від точки A до точки B?
    < Три.
    > Точку C пересунули на 2 кроки ліворуч. Які тепер її координати?
    < (2; 1).

    На сітці позначено точки A, B і C:
    5 . . . . . .
    4 . A . . B .
    3 . . . . . .
    2 . . . . . .
    1 . . . . C .
    0 . . . . . .
      0 1 2 3 4 5
    > Які координати точки B?
    < (4; 4).
    > Яка точка має координати (1; 4)?
    < A.

As in the measure records (core/measure.py), no one acts: a record
shows three points, as numbers or on a picture of the grid, and asks
what follows from where they are. A point's first number is how many
steps it lies to the right of zero, its second how many steps up; the
text says so in half of the records. Which of two points lies farther
right, left, higher or lower is asked only of two that differ that way;
how many steps lie between two only of two in one row or one column;
where a point moved by so many steps ends up only of a move that stays
on the grid. Every answer is computed from the points, and
`nsm.validate` reads the points back from the text and computes them
again.

The grammar's `grid` section says it: `xy` writes a pair of numbers,
`point` a point with its letter, `and` joins the last of a list,
`numbers` and `picture` open a record, `rule` says what the numbers
mean, `coords`, `at`, the comparisons `right`, `left`, `above`,
`below`, `move` (with `move_part`, `dirs` and the `steps` forms by
plural category) and `distance` ask; a number of steps is answered as
a number said on its own («один», «uno»).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from nsm.core.arithmetic import number
from nsm.core.realize import Language, capitalized, listed
from nsm.core import draws

SIZE = 6                  # the grid's numbers go from 0 to SIZE - 1
LANDMARKS = ("park", "school", "bridge", "garden", "lake", "shop", "house", "station",
             "library", "museum", "tower", "fountain", "river", "mountain",
             "shoe_repair", "internet_cafe", "market", "company_office")
NAMES = "ABC"             # the points of a record
EMPTY = "."               # a place of the picture where no point is
SIDES = {"right": (0, 1), "left": (0, -1), "above": (1, 1), "below": (1, -1)}
DIRS = {"right": (1, 0), "left": (-1, 0), "up": (0, 1), "down": (0, -1)}
RULE = 0.5                # how often the text says what the numbers mean
ALIGNED = 0.7             # how often two points of a numbers record share a row or a column
RECORDS = 120             # records of each kind: numbers, picture


@dataclass(frozen=True, slots=True)
class Point:
    name: str
    x: int
    y: int


@dataclass(frozen=True, slots=True)
class Question:
    kind: str             # coords, at, right, left, above, below, move, distance
    a: str = ""           # the point asked about
    b: str = ""           # the other point of a comparison or a distance
    x: int = 0            # at: the place asked about; move: the steps right (or left, < 0)
    y: int = 0            # at: the place; move: the steps up (or down, < 0)


@dataclass(frozen=True, slots=True)
class Record:
    points: tuple[Point, ...]
    picture: bool         # drawn on the grid, or said as numbers
    rule: bool            # the text says what the numbers mean
    questions: tuple[Question, ...]
    landmarks: tuple[str, ...] = ()      # legend in A, B, C order


def answer(points, q: Question) -> str | int | tuple[int, int] | None:
    """What the points give: a point's name, a number of steps, or a
    place (x, y); None where they do not give one."""
    at = {p.name: (p.x, p.y) for p in points}
    if q.kind == "coords":
        return at.get(q.a)
    if q.kind == "at":
        found = [p.name for p in points if (p.x, p.y) == (q.x, q.y)]
        return found[0] if len(found) == 1 else None
    if q.a not in at or (q.b and q.b not in at):
        return None
    if q.kind in SIDES:
        axis, sign = SIDES[q.kind]
        a, b = at[q.a][axis], at[q.b][axis]
        return None if a == b else q.a if sign * (a - b) > 0 else q.b
    if q.kind == "distance":
        (ax, ay), (bx, by) = at[q.a], at[q.b]
        return abs(ax - bx) + abs(ay - by) if ax == bx or ay == by else None
    x, y = at[q.a][0] + q.x, at[q.a][1] + q.y          # move
    return (x, y) if 0 <= x < SIZE and 0 <= y < SIZE else None


def _place(rng: random.Random, taken: set) -> tuple[int, int]:
    return rng.choice([(x, y) for x in range(SIZE) for y in range(SIZE) if (x, y) not in taken])


def _points(rng: random.Random, aligned: bool) -> tuple[Point, ...]:
    """Three points in three places; with `aligned`, the first two in one
    row or one column."""
    a = _place(rng, set())
    if aligned:
        row = rng.random() < 0.5
        b = rng.choice([(x, a[1]) if row else (a[0], x) for x in range(SIZE)
                        if x != (a[0] if row else a[1])])
    else:
        b = _place(rng, {a})
    c = _place(rng, {a, b})
    places = [a, b, c]
    rng.shuffle(places)
    return tuple(Point(n, *xy) for n, xy in zip(NAMES, places))


def _compare(rng: random.Random, points, but: tuple = ()) -> Question | None:
    """Which of two points lies farther one way, of two that differ that
    way; not one asked already."""
    asked = [Question(side, a.name, b.name) for side in SIDES for a in points for b in points
             if a.name != b.name and answer(points, Question(side, a.name, b.name))]
    asked = [q for q in asked if (q.a, q.b) not in but and (q.b, q.a) not in but]
    return rng.choice(asked) if asked else None


def _move(rng: random.Random, points) -> Question | None:
    """A point moved one way or two (one along each axis) by 1 to 4 steps,
    staying on the grid."""
    moves = []
    for p in points:
        for dx in range(-4, 5):
            for dy in range(-4, 5):
                if (dx or dy) and answer(points, Question("move", p.name, x=dx, y=dy)):
                    moves.append(Question("move", p.name, x=dx, y=dy))
    return rng.choice(moves) if moves else None


def _numbers(i: int) -> Record:
    """Three points as numbers: a comparison, the steps between two in
    one row or column (another comparison if none are), a move."""
    rng = draws.rng(f"grid:numbers:{i}")
    points = _points(rng, rng.random() < ALIGNED)
    first = _compare(rng, points)
    pairs = [(a.name, b.name) for a in points for b in points if a.name < b.name
             and answer(points, Question("distance", a.name, b.name))]
    if pairs:
        a, b = rng.choice(pairs)
        if rng.random() < 0.5:
            a, b = b, a
        second = Question("distance", a, b)
    else:
        second = _compare(rng, points, but=((first.a, first.b),))
    return Record(points, False, rng.random() < RULE, (first, second, _move(rng, points)))


def _legend(i: int) -> tuple[str, ...]:
    """Shuffle a fresh deck every six maps so each place occurs equally often."""
    per_round = len(LANDMARKS) // len(NAMES)
    turn, index = divmod(i, per_round)
    deck = list(LANDMARKS)
    draws.rng(f"grid:landmarks:{turn}").shuffle(deck)
    start = index * len(NAMES)
    return tuple(deck[start:start + len(NAMES)])


def _picture(i: int) -> Record:
    """Three points on a picture of the grid: one's coordinates, which
    one is at a place, and a comparison."""
    rng = draws.rng(f"grid:picture:{i}")
    points = _points(rng, rng.random() < ALIGNED / 2)
    one, other = rng.sample(points, 2)
    return Record(points, True, rng.random() < RULE,
                  (Question("coords", one.name), Question("at", x=other.x, y=other.y),
                   _compare(rng, points)),
                  _legend(i // 2) if i % 2 else ())


def made() -> list[Record]:
    """RECORDS of each kind; no record twice."""
    out = [_numbers(i) for i in range(RECORDS)] + [_picture(i) for i in range(RECORDS)]
    return list(dict.fromkeys(out))


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made()]


def xy(lang: Language, x: int, y: int) -> str:
    return lang.grid["xy"].format(x=x, y=y)


def picture(points) -> list[str]:
    """The grid drawn line by line, the top row first, its numbers on the
    left and below."""
    at = {(p.x, p.y): p.name for p in points}
    rows = [f"{y} " + " ".join(at.get((x, y), EMPTY) for x in range(SIZE))
            for y in reversed(range(SIZE))]
    return rows + ["  " + " ".join(str(x) for x in range(SIZE))]


def steps(lang: Language, n: int) -> str:
    """«2 кроки», "1 step"."""
    return f"{n} {lang.grid['steps'][lang.plural(n)]}"


def ask(lang: Language, q: Question) -> str:
    g = lang.grid
    if q.kind == "coords":
        return g["coords"].format(p=q.a)
    if q.kind == "at":
        return g["at"].format(xy=xy(lang, q.x, q.y))
    if q.kind in SIDES:
        return g[q.kind].format(a=q.a, b=q.b)
    if q.kind == "distance":
        return g["distance"].format(a=q.a, b=q.b)
    parts = [g["move_part"].format(n=steps(lang, abs(n)), dir=g["dirs"][word])
             for n, word in ((q.x, "right" if q.x > 0 else "left"),
                             (q.y, "up" if q.y > 0 else "down")) if n]
    return g["move"].format(p=q.a, moves=f" {g['and']} ".join(parts))


def said(lang: Language, value) -> str:
    """An answer in words: a point's name, a number of steps, a place."""
    if isinstance(value, tuple):
        return xy(lang, *value) + "."
    if isinstance(value, int):
        return capitalized(number(lang, value)) + "."
    return f"{value}."


def exchange(lang: Language, r: Record, q: Question) -> tuple[str, str | None]:
    """Read the same question through a map legend when the drawing has one."""
    value = answer(r.points, q)
    if not r.landmarks:
        return lang.fill(ask(lang, q)), None if value is None else said(lang, value)
    words = lang.grid["map"]
    labels = {p: words["places"][k] for p, k in zip(NAMES, r.landmarks, strict=True)}
    if q.kind == "coords":
        text = words["coords"].format(p=labels[q.a])
    elif q.kind == "at":
        text = words["at"].format(xy=xy(lang, q.x, q.y))
    else:
        text = words["compare"].format(a=labels[q.a], b=labels[q.b], dir=words["directions"][q.kind])
    if isinstance(value, str):
        value = capitalized(labels[value])
    return lang.fill(text), None if value is None else said(lang, value)


def opening(lang: Language, r: Record) -> list[str]:
    """The points as numbers in one sentence and, by the record's draw,
    what the numbers mean; or what the numbers mean, then the points
    named and drawn. The drawing is no sentence: no euphony touches it."""
    g = lang.grid
    if r.picture:
        if r.landmarks:
            words = g["map"]
            legend = ", ".join(f"{p} — {words['places'][k]}" for p, k in zip(NAMES, r.landmarks, strict=True))
            return [words["orientation"], legend + "."] + picture(r.points)
        names = listed([p.name for p in r.points], lang.grid["and"])
        said = ([g["rule"]] if r.rule else []) + [g["picture"].format(list=names)]
        return [lang.fill(line) for line in said] + picture(r.points)
    points = [g["point"].format(p=p.name, xy=xy(lang, p.x, p.y)) for p in r.points]
    first = g["numbers"].format(list=listed(points, lang.grid["and"]))
    return [lang.fill(f"{first} {g['rule']}" if r.rule else first)]


def render(lang: Language, r: Record) -> str:
    lines = opening(lang, r)
    for q in r.questions:
        question, expected = exchange(lang, r, q)
        lines.append(f"> {question}")
        lines.append(f"< {expected}")
    return "\n".join(lines)
