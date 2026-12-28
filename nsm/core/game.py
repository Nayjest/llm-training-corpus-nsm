"""Game records: a game's rules, a position in it, and what follows.

    Двоє грають у хрестики-нулики на полі три на три. Ходять по черзі:
    перший ставить X, другий — O. Виграє той, хто першим поставить три
    свої знаки в ряд: по горизонталі, по вертикалі чи по діагоналі.
    Клітинку називають, як точку на сітці: спершу номер стовпчика, потім
    номер рядка. Ось яке зараз поле:
    3 X . O
    2 . O .
    1 X . .
      1 2 3
    > Чий зараз хід: X чи O?
    < X.
    > Чи може X виграти наступним ходом?
    < Так.
    > Куди X має поставити свій знак, щоб виграти одразу?
    < (1; 2).

As in the grid records (core/grid.py), no one acts: a record shows a
position of tic-tac-toe, drawn as the grid is, with its rows numbered
from below and its columns from the left, and asks what follows from
it. Every position is one a game can reach: X moves first, the two take
turns, and a game stops when someone has three in a row or the board is
full. A position still in play asks whose turn it is and whether that
player can win with the next move (yes or no, half each), then where to
put the mark to win at once, or, with no win at hand, where to put it so
the other does not win next — each only where there is one such square;
else how many moves were made. A finished position asks who won (nobody
on a full board without a row) and how many moves were made. Half of
the records say the rules; one that answers with a square says how a
square is named. A solver gives every answer, and `nsm.validate` reads
the board back from the text and solves it again.

The grammar's `game` section says it: `rules`, `cells` and `board` open
a record, `turn`, `can_win`, `win`, `block`, `winner` and `moves` ask,
`nobody` answers a draw; a square is written as `grid.xy`. The other
games of these records are the city chain (core/chain.py) and the
pebble game (core/pebbles.py).
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache

from nsm.core import chain, pebbles
from nsm.core.arithmetic import number
from nsm.core.grid import EMPTY
from nsm.core.realize import Language, capitalized

SIDE = 3
LINES = ([[(x, y) for x in range(SIDE)] for y in range(SIDE)]                 # rows
         + [[(x, y) for y in range(SIDE)] for x in range(SIDE)]              # columns
         + [[(i, i) for i in range(SIDE)], [(i, SIDE - 1 - i) for i in range(SIDE)]])
MARKS = ("X", "O")
RULE = 0.5                # how often the text says the rules
PLAYING = 160             # records of a position in play
OVER = 80                 # records of a finished game
LEAST = 3                 # marks on the board at least


@dataclass(frozen=True, slots=True)
class Question:
    kind: str             # turn, can_win, win, block, winner, moves
    mark: str = ""        # the player asked about


@dataclass(frozen=True, slots=True)
class Record:
    board: tuple[tuple[int, int, str], ...]     # (x, y, mark) of every mark, 0-based
    rule: bool            # the text says the rules
    questions: tuple[Question, ...]


def placed(board) -> dict[tuple[int, int], str]:
    return {(x, y): mark for x, y, mark in board}


def winner(at: dict) -> str | None:
    """The mark with three in a row, if one has."""
    for line in LINES:
        marks = {at.get(cell) for cell in line}
        if len(marks) == 1 and None not in marks:
            return marks.pop()
    return None


def to_move(at: dict) -> str:
    return MARKS[sum(1 for m in at.values() if m == "X") - sum(1 for m in at.values() if m == "O")]


def free(at: dict) -> list[tuple[int, int]]:
    return [(x, y) for y in range(SIDE) for x in range(SIDE) if (x, y) not in at]


def winning(at: dict, mark: str) -> list[tuple[int, int]]:
    """The squares where `mark` makes three in a row with one move."""
    return [cell for cell in free(at) if winner({**at, cell: mark}) == mark]


def over(at: dict) -> bool:
    return winner(at) is not None or not free(at)


def reachable(at: dict) -> bool:
    """Whether a game reaches this board: X first, then by turns, no move
    after a row of three."""
    xs = sum(1 for m in at.values() if m == "X")
    os = sum(1 for m in at.values() if m == "O")
    if xs - os not in (0, 1):
        return False
    rows = {m for m in MARKS for line in LINES if all(at.get(c) == m for c in line)}
    if len(rows) > 1:
        return False
    if rows == {"X"}:
        return xs == os + 1         # X made the row with the last move
    if rows == {"O"}:
        return xs == os
    return True


def positions() -> list[dict]:
    """Every board a game reaches, each once, in a fixed order."""
    seen, order, stack = set(), [], [{}]
    while stack:
        at = stack.pop()
        key = tuple(sorted(at.items()))
        if key in seen:
            continue
        seen.add(key)
        order.append(at)
        if not over(at):
            mark = to_move(at)
            stack += [{**at, cell: mark} for cell in reversed(free(at))]
    return order


def answer(at: dict, q: Question) -> str | int | bool | tuple[int, int] | None:
    """What the board gives: a mark, a square, a number of moves, yes or
    no; None where it gives none, or more than one square."""
    if q.kind == "winner":
        return winner(at) or ("" if not free(at) else None)
    if q.kind == "moves":
        return len(at)
    if over(at):
        return None
    mark = to_move(at)
    if q.kind == "turn":
        return mark
    if q.kind == "can_win":
        return bool(winning(at, mark)) if q.mark == mark else None
    if q.kind == "win":
        cells = winning(at, mark)
        return cells[0] if len(cells) == 1 and q.mark == mark else None
    other = MARKS[1 - MARKS.index(mark)]                  # block
    cells = winning(at, other)
    return (cells[0] if len(cells) == 1 and not winning(at, mark) and q.mark == mark
            else None)


def _playing(at: dict) -> tuple[Question, ...]:
    mark = to_move(at)
    asked = [Question("turn"), Question("can_win", mark)]
    for kind in ("win", "block"):
        if answer(at, Question(kind, mark)) is not None:
            return (*asked, Question(kind, mark))
    return (*asked, Question("moves"))


@cache
def _boards() -> tuple[Record, ...]:
    """PLAYING positions in play, half with a win at hand, and OVER
    finished games: every draw (a game reaches 16) and the rest won;
    LEAST marks at least."""
    rng = random.Random("game:tictactoe")
    found = [at for at in positions() if len(at) >= LEAST]
    playing = [at for at in found if not over(at)]
    can = [at for at in playing if winning(at, to_move(at))]
    cannot = [at for at in playing if not winning(at, to_move(at))]
    won = [at for at in found if winner(at)]
    drawn = [at for at in found if over(at) and not winner(at)]
    picked = (rng.sample(can, PLAYING // 2) + rng.sample(cannot, PLAYING // 2)
              + rng.sample(won, OVER - len(drawn)) + drawn)
    out = []
    for at in picked:
        questions = (_playing(at) if not over(at)
                     else (Question("winner"), Question("moves")))
        board = tuple((x, y, m) for (x, y), m in sorted(at.items(), key=lambda c: (c[0][1], c[0][0])))
        out.append(Record(board, rng.random() < RULE, questions))
    return tuple(out)


def made() -> list[Record]:
    return list(_boards())


def iter_records(lang: Language) -> Iterator[tuple[Record | chain.Chain | pebbles.Record, str]]:
    """The tic-tac-toe positions, then the city chains (core/chain.py)
    and the pebble games (core/pebbles.py)."""
    for r in _boards():
        yield r, render(lang, r)
    yield from chain.records(lang)
    yield from pebbles.records(lang)


def records(lang: Language) -> list[tuple[Record | chain.Chain | pebbles.Record, str]]:
    return list(iter_records(lang))


def drawing(board) -> list[str]:
    """The board line by line, the top row first, its numbers on the
    left and below, from 1."""
    at = placed(board)
    rows = [f"{y + 1} " + " ".join(at.get((x, y), EMPTY) for x in range(SIDE))
            for y in reversed(range(SIDE))]
    return rows + ["  " + " ".join(str(x + 1) for x in range(SIDE))]


def square(lang: Language, cell: tuple[int, int]) -> str:
    """A square as the grid writes a point, counted from 1: «(1; 2)»."""
    return lang.grid["xy"].format(x=cell[0] + 1, y=cell[1] + 1)


def ask(lang: Language, q: Question) -> str:
    g = lang.game
    other = MARKS[1 - MARKS.index(q.mark)] if q.mark else ""
    return g[q.kind].format(p=q.mark, q=other)


def said(lang: Language, value) -> str:
    """An answer in words: a mark, a square, a number, yes or no, nobody."""
    if isinstance(value, bool):
        return lang.answers["yes" if value else "no"]
    if isinstance(value, tuple):
        return square(lang, value) + "."
    if isinstance(value, int):
        return capitalized(number(lang, value)) + "."
    return f"{value or lang.game['nobody']}."


def asks_square(r: Record) -> bool:
    return any(q.kind in ("win", "block") for q in r.questions)


def opening(lang: Language, r: Record) -> list[str]:
    """The rules (by the record's draw), how a square is named (if an
    answer is one), then the board."""
    g = lang.game
    said_first = ([g["rules"]] if r.rule else []) + ([g["cells"]] if asks_square(r) else [])
    lead = " ".join(said_first + [g["board"]])
    return [lang.fill(lead)] + drawing(r.board)


def render(lang: Language, r: Record) -> str:
    at = placed(r.board)
    lines = opening(lang, r)
    for q in r.questions:
        lines.append(f"> {lang.fill(ask(lang, q))}")
        lines.append(f"< {said(lang, answer(at, q))}")
    return "\n".join(lines)
