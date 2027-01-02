"""Shape records: a figure or angles drawn on a big grid, and what they are.

    На малюнку фігура і точка P:
    . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . …
    . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . …
    . . . . . . . . . . . . . B # # . . . . . . . . . . . . . . . . …
    . . . . . . . . . . . . # . . . # # # . . . . . . . . . . . . . …
    …
    > Яка це фігура?
    < Квадрат.
    > Скільки в неї сторін?
    < Чотири.
    > Кут C прямий, гострий чи тупий?
    < Прямий.
    > Точка P лежить усередині фігури чи поза нею?
    < Поза нею.

    На малюнку кути AOB і BOC:
    …
    > Кут AOB прямий, гострий чи тупий?
    < Гострий.
    > Кут BOC прямий, гострий чи тупий?
    < Тупий.
    > Який кут більший: AOB чи BOC?
    < BOC.

As in the grid records (core/grid.py), no one acts: a record draws on a
grid of 20, 28 or 36 cells a side, the top row first, a cell `.`, a
line `#`, a point its letter, and asks what the drawing shows. A figure
is a triangle, a square, a rectangle or a circle, its sides at any slope;
the corners are lettered A, B, C, D in order around it, a circle has its
centre O. The point P lies inside the figure or outside it, never near
its line. An angle record draws two or three rays from one point O, to
A, B and C, each turning the same way: the angle AOB, or the angles AOB
and BOC side by side.

Every answer is computed from the points. An angle is right when the
dot product of its two sides is zero, acute when it is more, obtuse
when less; the corners of a drawn figure have whole numbers, so a right
angle is exactly right, and an angle asked about that is not right lies
at least CLEAR degrees from one, so the drawing shows which it is. Two
angles compared differ by at least APART degrees. `nsm.validate` reads
the letters back from the drawing, draws the figure again from them,
checks that it is the drawing, and answers again.

The grammar's `shape` section says it: `figure`, `angle` and `angles`
open a record, `names` names the figures, `what`, `sides`, `corners`
(with `none` for a circle), `vertex` (with `kinds`), `inside` and
`inside_angle` (each with what is answered) and `bigger` ask.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from nsm.core.arithmetic import number
from nsm.core.realize import Language, capitalized
from nsm.core import draws

SIZES = (20, 28, 36)      # cells a side: a cell is about a token, so the largest fits a row of
                          # 2,048 ([books] records) and the smallest nearly one of 512
EMPTY, LINE = ".", "#"
KINDS = ("triangle", "square", "rectangle", "circle")
# the figures of one size, in turn: triangles of three kinds, the others
ORDER = ("triangle", "square", "rectangle", "circle", "triangle", "rectangle",
         "square", "triangle", "circle", "rectangle", "triangle", "square")
TRIANGLES = ("right", "obtuse", "acute")
LETTERS = "OABCDP"        # the order marks are kept in
EDGE = 2                  # cells left empty along the border
MARGIN = 2                # cells at least between the point P and a line (`margin`)
TRIES = 200               # points drawn for P before it goes to the other side
CLEAR = 15                # degrees at least between an angle asked about and a right one
APART = 15                # degrees at least between two angles compared
ANGLES = 8                # angle records of each size; figure records: len(ORDER)
# the ways a side or a ray may go, one of each slope
WAYS = tuple(sorted({(p // math.gcd(p, q), q // math.gcd(p, q))
                     for p in range(0, 8) for q in range(0, 8) if p or q}))


@dataclass(frozen=True, slots=True)
class Mark:
    name: str
    x: int
    y: int


@dataclass(frozen=True, slots=True)
class Question:
    kind: str             # figure, sides, corners, angle, inside, bigger
    a: str = ""           # angle: a corner or «AOB»; inside: the point; bigger: an angle
    b: str = ""           # inside: the angle it may lie in; bigger: the other angle


@dataclass(frozen=True, slots=True)
class Record:
    size: int
    figure: str           # one of KINDS, or "angles"
    marks: tuple[Mark, ...]   # in the order of LETTERS
    radius: int           # a circle's; 0 for the others
    questions: tuple[Question, ...]


def segment(a: tuple[int, int], b: tuple[int, int]) -> list[tuple[int, int]]:
    """The cells of a straight line from a to b (Bresenham)."""
    (x, y), (x1, y1) = a, b
    dx, dy = abs(x1 - x), -abs(y1 - y)
    sx, sy = (1 if x < x1 else -1), (1 if y < y1 else -1)
    err, out = dx + dy, []
    while True:
        out.append((x, y))
        if (x, y) == (x1, y1):
            return out
        e2 = 2 * err
        if e2 >= dy:
            err, x = err + dy, x + sx
        if e2 <= dx:
            err, y = err + dx, y + sy


def ring(cx: int, cy: int, r: int) -> set[tuple[int, int]]:
    """The cells of a circle (the midpoint algorithm)."""
    out, x, y, d = set(), r, 0, 1 - r
    while x >= y:
        for a, b in ((x, y), (y, x)):
            out |= {(cx + sa * a, cy + sb * b) for sa in (1, -1) for sb in (1, -1)}
        y += 1
        if d < 0:
            d += 2 * y + 1
        else:
            x -= 1
            d += 2 * (y - x) + 1
    return out


def at(r: Record) -> dict[str, tuple[int, int]]:
    return {m.name: (m.x, m.y) for m in r.marks}


def corners(r: Record) -> list[tuple[int, int]]:
    """A figure's corners in order around it."""
    return [(m.x, m.y) for m in r.marks if m.name in "ABCD"]


def rays(r: Record) -> list[tuple[int, int]]:
    """Where an angle record's rays end, in turn."""
    return [(m.x, m.y) for m in r.marks if m.name in "ABC"]


def lines(r: Record) -> set[tuple[int, int]]:
    """The cells the record's lines go through."""
    if r.figure == "circle":
        return ring(*at(r)["O"], r.radius)
    if r.figure == "angles":
        o = at(r)["O"]
        return {c for end in rays(r) for c in segment(o, end)}
    ps = corners(r)
    return {c for a, b in zip(ps, ps[1:] + ps[:1]) for c in segment(a, b)}


def picture(r: Record) -> list[str]:
    """The grid drawn line by line, the top row first."""
    cells = dict.fromkeys(lines(r), LINE) | {(m.x, m.y): m.name for m in r.marks}
    return [" ".join(cells.get((x, y), EMPTY) for x in range(r.size))
            for y in reversed(range(r.size))]


def _sub(a, b) -> tuple[int, int]:
    return a[0] - b[0], a[1] - b[1]


def _cross(u, v) -> int:
    return u[0] * v[1] - u[1] * v[0]


def _dot(u, v) -> int:
    return u[0] * v[0] + u[1] * v[1]


def degrees(o, a, b) -> float:
    """The angle at o between the lines to a and to b."""
    u, v = _sub(a, o), _sub(b, o)
    return math.degrees(math.atan2(abs(_cross(u, v)), _dot(u, v)))


def kind(o, a, b) -> str:
    """right, acute or obtuse, by the sign of the dot product."""
    d = _dot(_sub(a, o), _sub(b, o))
    return "right" if d == 0 else "acute" if d > 0 else "obtuse"


def _distance(p, a, b) -> float:
    """From the point p to the line from a to b."""
    (ux, uy), (wx, wy) = _sub(b, a), _sub(p, a)
    t = max(0.0, min(1.0, (ux * wx + uy * wy) / (ux * ux + uy * uy)))
    return math.hypot(wx - t * ux, wy - t * uy)


def _vertex(r: Record, name: str) -> tuple[tuple, tuple, tuple]:
    """The angle a question names: a figure's corner with the corners on
    either side of it, or «AOB»: O with A and B."""
    if len(name) == 3:
        m = at(r)
        return m[name[1]], m[name[0]], m[name[2]]
    ps = corners(r)
    i = "ABCD".index(name)
    return ps[i], ps[i - 1], ps[(i + 1) % len(ps)]


def inside(r: Record, p, angle: str = "") -> bool:
    """Whether p lies inside the figure, or inside the angle named."""
    if angle:
        o, a, b = _vertex(r, angle)
        turn = _cross(_sub(a, o), _sub(b, o))
        return (_cross(_sub(a, o), _sub(p, o)) * turn > 0
                and _cross(_sub(p, o), _sub(b, o)) * turn > 0)
    if r.figure == "circle":
        return math.dist(p, at(r)["O"]) < r.radius
    ps = corners(r)
    turns = [_cross(_sub(b, a), _sub(p, a)) for a, b in zip(ps, ps[1:] + ps[:1])]
    return all(t > 0 for t in turns) or all(t < 0 for t in turns)


def _near(r: Record, p) -> float:
    """How far p lies from the record's nearest line."""
    if r.figure == "circle":
        return abs(math.dist(p, at(r)["O"]) - r.radius)
    if r.figure == "angles":
        o = at(r)["O"]
        return min(_distance(p, o, end) for end in rays(r))
    ps = corners(r)
    return min(_distance(p, a, b) for a, b in zip(ps, ps[1:] + ps[:1]))


def shape_of(r: Record) -> str | None:
    """What the corners make: a triangle, a square (four sides the same,
    the corners right), a rectangle (the corners right); a circle has its
    centre and a radius. None for any other."""
    if r.figure in ("circle", "angles"):
        return r.figure
    ps = corners(r)
    if len(ps) == 3:
        return "triangle" if _cross(_sub(ps[1], ps[0]), _sub(ps[2], ps[0])) else None
    if len(ps) != 4 or any(kind(ps[i], ps[i - 1], ps[(i + 1) % 4]) != "right" for i in range(4)):
        return None
    sides = {_dot(_sub(b, a), _sub(b, a)) for a, b in zip(ps, ps[1:] + ps[:1])}
    return "square" if len(sides) == 1 else "rectangle"


def answer(r: Record, q: Question) -> str | int | bool | None:
    """What the drawing gives: a figure, a number of sides or corners, an
    angle's kind, whether a point is inside, the bigger angle's name."""
    if q.kind == "figure":
        return shape_of(r)
    if q.kind == "sides":
        return len(corners(r))
    if q.kind == "corners":
        return 0 if r.figure == "circle" else len(corners(r))
    if q.kind == "angle":
        return kind(*_vertex(r, q.a))
    if q.kind == "inside":
        return inside(r, at(r)[q.a], q.b)
    a, b = degrees(*_vertex(r, q.a)), degrees(*_vertex(r, q.b))    # bigger
    return None if abs(a - b) < APART else q.a if a > b else q.b


def _clear(o, a, b) -> bool:
    """An angle the drawing shows plainly: right, or far from right."""
    return kind(o, a, b) == "right" or abs(degrees(o, a, b) - 90) >= CLEAR


def _placed(rng: random.Random, size: int, offsets: list[tuple[int, int]]):
    """Where to put the first of some points, the others at these offsets
    from it, all of them inside the border; None if they cannot be."""
    xs, ys = [0, *(x for x, _ in offsets)], [0, *(y for _, y in offsets)]
    lo_x, hi_x = EDGE - min(xs), size - 1 - EDGE - max(xs)
    lo_y, hi_y = EDGE - min(ys), size - 1 - EDGE - max(ys)
    if lo_x > hi_x or lo_y > hi_y:
        return None
    return rng.randint(lo_x, hi_x), rng.randint(lo_y, hi_y)


def _way(rng: random.Random) -> tuple[int, int]:
    """A slope and which way along it: any of the eight turns of WAYS."""
    p, q = rng.choice(WAYS)
    return rng.choice([(p, q), (-q, p), (-p, -q), (q, -p)])


def _box(rng: random.Random, size: int, square: bool) -> list[tuple[int, int]]:
    """A square or a rectangle (its sides 1.5 to 3 times one another) at
    some slope, a side at least a quarter of the grid."""
    while True:
        p, q = _way(rng)
        unit = math.hypot(p, q)
        least = math.ceil(size * 0.25 / unit)
        s = rng.randint(least, max(least, int(size * 0.6 / unit)))
        t = s if square else round(s * rng.uniform(1.5, 3.0) ** rng.choice((1, -1)))
        u, v = (s * p, s * q), (-t * q, t * p)
        if t * unit < size * 0.2 or not square and not 1.5 <= max(s, t) / min(s, t) <= 3:
            continue                                  # a short side that rounds to the long one is a square
        offsets = [u, (u[0] + v[0], u[1] + v[1]), v]
        start = _placed(rng, size, offsets)
        if start:
            return [start] + [(start[0] + x, start[1] + y) for x, y in offsets]


def _triangle(rng: random.Random, size: int, of: str) -> list[tuple[int, int]]:
    """A triangle with a right angle, with an obtuse one (110 to 135°, the
    others at least 20°), or with all three acute (35 to 75°); every side
    at least 0.3 of the grid."""
    while True:
        if of == "right":
            p, q = _way(rng)
            unit = math.hypot(p, q)
            s, t = (rng.randint(math.ceil(size * 0.3 / unit), int(size * 0.8 / unit))
                    for _ in range(2))
            if not 0.364 <= s / t <= 2.747:              # the other two from 20 to 70°
                continue
            ps = [(0, 0), (s * p, s * q), (-t * q, t * p)]
        else:
            ps = [(rng.randint(EDGE, size - 1 - EDGE), rng.randint(EDGE, size - 1 - EDGE))
                  for _ in range(3)]
        if any(math.dist(a, b) < size * 0.3 for a, b in zip(ps, ps[1:] + ps[:1])):
            continue
        angles = [degrees(ps[i], ps[i - 1], ps[(i + 1) % 3]) for i in range(3)]
        if (of == "obtuse" and not (110 <= max(angles) <= 135 and min(angles) >= 20)
                or of == "acute" and not (35 <= min(angles) and max(angles) <= 75)):
            continue
        start = _placed(rng, size, [_sub(b, ps[0]) for b in ps[1:]])
        if start:
            moved = [(start[0] + x - ps[0][0], start[1] + y - ps[0][1]) for x, y in ps]
            if rng.random() < 0.5:                    # the letters go round either way
                moved = moved[:1] + moved[:0:-1]
            return moved


def margin(size: int) -> int:
    """How far P keeps from every line on a grid of `size`: MARGIN cells, a
    cell more for each 32 cells a side past 32."""
    return MARGIN + max(0, size - 1) // 32


def _point(rng: random.Random, r: Record, angle: str = "") -> Mark:
    """P inside the figure or the angle, or outside, by a toss; never
    within `margin` of a line, and for an angle within the length of its
    shorter ray from O. A small figure may have no point so far inside:
    after TRIES points P goes outside."""
    want = rng.random() < 0.5
    reach = min(math.dist(at(r)["O"], end) for end in rays(r)) * 0.85 if angle else 0
    tries = 0
    while True:
        p = (rng.randint(EDGE, r.size - 1 - EDGE), rng.randint(EDGE, r.size - 1 - EDGE))
        if (inside(r, p, angle) == want and _near(r, p) >= margin(r.size)
                and (not angle or math.dist(p, at(r)["O"]) <= reach)
                and p not in {(m.x, m.y) for m in r.marks}):
            return Mark("P", *p)
        tries += 1
        if tries == TRIES and want:
            want = False


def _figure(size: int, i: int) -> Record:
    """A figure of ORDER's turn and the point P: what it is, how many
    sides or corners, a corner's kind, whether P is inside."""
    rng = draws.rng(f"shape:figure:{size}:{i}")
    figure = ORDER[i % len(ORDER)]
    if figure == "circle":
        radius = rng.randint(size // 6, min(int(size * 0.4), (size - 1 - 2 * EDGE) // 2))   # inside the border
        centre = _placed(rng, size, [(-radius, -radius), (radius, radius)])
        r = Record(size, figure, (Mark("O", *centre),), radius, ())
    else:
        turns = SIZES.index(size) * ORDER.count("triangle") + ORDER[:i].count("triangle")
        of = TRIANGLES[turns % len(TRIANGLES)]
        ps = (_triangle(rng, size, of) if figure == "triangle"
              else _box(rng, size, figure == "square"))
        turn = rng.randrange(len(ps))
        ps = ps[turn:] + ps[:turn]
        r = Record(size, figure, tuple(Mark(n, *p) for n, p in zip("ABCD", ps)), 0, ())
    asked = [Question("figure"),
             Question("corners" if figure == "circle" else rng.choice(("sides", "corners")))]
    if figure == "triangle" or figure != "circle" and rng.random() < 0.5:
        clear = [n for n in "ABCD"[:len(corners(r))] if _clear(*_vertex(r, n))]
        odd = [n for n in clear if kind(*_vertex(r, n)) != "acute"]
        asked.append(Question("angle", rng.choice(odd if odd and rng.random() < 0.6 else clear)))
    r = Record(size, figure, r.marks + (_point(rng, r),), r.radius, ())
    return Record(size, figure, r.marks, r.radius, (*asked, Question("inside", "P")))


def _ray(rng: random.Random, size: int, after: tuple[int, int] | None, of: str, sign: int):
    """A ray's way: any, or turned from `after` by `sign` (1 to the left)
    into an angle of the kind asked: right exactly, acute 20 to 75°,
    obtuse 105 to 160°."""
    if after is None:
        return _way(rng)
    if of == "right":
        return (-after[1], after[0]) if sign > 0 else (after[1], -after[0])
    span = (20, 75) if of == "acute" else (105, 160)
    ways = [w for w in {(sx * p, sy * q) for p, q in WAYS for sx in (1, -1) for sy in (1, -1)}
            if _cross(after, w) * sign > 0 and span[0] <= degrees((0, 0), after, w) <= span[1]]
    return rng.choice(sorted(ways))


def _angles(size: int, i: int) -> Record:
    """Rays from O: two, the angle AOB and the point P inside it or
    outside; or three, the angles AOB and BOC, turning the same way, of
    sizes APART apart. Each is asked of its kind; then P, or which angle
    is bigger."""
    rng = draws.rng(f"shape:angles:{size}:{i}")
    three = i % 2 == 1
    while True:
        sign = rng.choice((1, -1))
        kinds = [rng.choice(TRIANGLES) for _ in range(2 if three else 1)]
        ways = [_ray(rng, size, None, "", sign)]
        for of in kinds:
            ways.append(_ray(rng, size, ways[-1], of, sign))
        ends = []
        for p, q in ways:
            unit = math.hypot(p, q)
            k = rng.randint(math.ceil(size * 0.3 / unit), max(math.ceil(size * 0.3 / unit),
                                                             int(size * 0.55 / unit)))
            ends.append((k * p, k * q))
        if three and not APART <= abs(degrees((0, 0), *ends[:2]) - degrees((0, 0), *ends[1:])):
            continue
        if three and degrees((0, 0), ends[0], ends[2]) < 20:   # C not over A
            continue
        start = _placed(rng, size, ends)
        if start:
            break
    marks = (Mark("O", *start),) + tuple(Mark(n, start[0] + x, start[1] + y)
                                         for n, (x, y) in zip("ABC", ends))
    r = Record(size, "angles", marks, 0, ())
    if three:
        pair = ["AOB", "BOC"]
        rng.shuffle(pair)
        asked = (Question("angle", "AOB"), Question("angle", "BOC"), Question("bigger", *pair))
        return Record(size, "angles", marks, 0, asked)
    r = Record(size, "angles", marks + (_point(rng, r, "AOB"),), 0, ())
    return Record(size, "angles", r.marks, 0,
                  (Question("angle", "AOB"), Question("inside", "P", "AOB")))


def made() -> list[Record]:
    """len(ORDER) figures and ANGLES angle records of each size."""
    out = [_figure(size, i) for size in SIZES for i in range(len(ORDER))]
    out += [_angles(size, i) for size in SIZES for i in range(ANGLES)]
    return list(dict.fromkeys(out))


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made()]


def ask(lang: Language, q: Question) -> str:
    g = lang.shape
    if q.kind == "figure":
        return g["what"]
    if q.kind in ("sides", "corners"):
        return g[q.kind]
    if q.kind == "angle":
        return g["vertex"].format(a=q.a)
    if q.kind == "inside":
        return (g["inside_angle"]["ask"].format(p=q.a, a=q.b) if q.b
                else g["inside"]["ask"].format(p=q.a))
    return g["bigger"].format(a=q.a, b=q.b)


def said(lang: Language, q: Question, value) -> str:
    """An answer in words: a figure, a number (none for a circle's
    corners), an angle's kind, inside or outside, an angle's name."""
    g = lang.shape
    if q.kind == "figure":
        return capitalized(g["names"][value]) + "."
    if q.kind in ("sides", "corners"):
        return capitalized(number(lang, value) if value else g["none"]) + "."
    if q.kind == "angle":
        return capitalized(g["kinds"][value]) + "."
    if q.kind == "inside":
        where = g["inside_angle" if q.b else "inside"]
        return capitalized(where["inside" if value else "outside"]) + "."
    return f"{value}."


def opening(lang: Language, r: Record) -> list[str]:
    """What the drawing shows, then the drawing; no euphony touches it."""
    g = lang.shape
    if r.figure != "angles":
        first = g["figure"].format(p="P")
    elif "C" in at(r):
        first = g["angles"].format(a="AOB", b="BOC")
    else:
        first = g["angle"].format(a="AOB", p="P")
    return [lang.fill(first)] + picture(r)


def render(lang: Language, r: Record) -> str:
    out = opening(lang, r)
    for q in r.questions:
        out.append(f"> {lang.fill(ask(lang, q))}")
        out.append(f"< {said(lang, q, answer(r, q))}")
    return "\n".join(out)
