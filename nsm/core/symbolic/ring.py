"""A walk on a ring of places, told at once with its steps or a move a
turn: the move, then the ring's size added or taken away.

    > Show the steps: Positions 0 1 2 3 4 go round in a ring. Start at pos=4 and move moves=+5 (plus is forward).
    < 4+5=9 ; 9-5=4 ; =4.
    > On the ring 0 1 2 3 4 5 you start at pos=1. Move +3.
    < 4.
    > Then move +3.
    < 1.
"""

from __future__ import annotations

import random
import re

from nsm.core.symbolic.base import Kind, Record, number, numbers_in, tier


def _ring(rng: random.Random, i: int) -> dict:
    size = tier(i, (5, 8, 12, 16))
    move = 0
    while not move:
        move = rng.randint(-20, 20)
    return {"seq": tuple(range(size)), "pos": rng.randrange(size), "moves": (move,)}


def _ring_steps(r: Record) -> str:
    """The move, then the ring's size added or taken away until the
    place is on the ring: 2-7=-5 ; -5+5=0 ; =0."""
    size, (move,) = len(r.seq), r.moves
    now = r.pos + move
    steps = [f"{r.pos}{move:+d}={now}"]
    while now < 0:
        steps.append(f"{now}+{size}={now + size}")
        now += size
    while now >= size:
        steps.append(f"{now}-{size}={now - size}")
        now -= size
    return " ; ".join(steps + [f"={now}"])


def _read_ring(q: str) -> dict | None:
    seq, pos = numbers_in(q), number("pos", q)
    moves = number("moves", q)
    if moves is None:                        # a move a turn: +1, -2 as written
        moves = tuple(int(m) for m in re.findall(r"(?<![\w=])[+-]\d+", q))
    else:
        moves = (moves,)
    return {"seq": seq, "pos": pos, "moves": moves} if seq and pos is not None and moves else None


def _walk(rng: random.Random, i: int) -> dict:
    size = rng.randint(4, 9)
    turns = rng.randint(2, 5)
    return {"seq": tuple(range(size)), "pos": rng.randrange(size),
            "moves": tuple(rng.choice((-3, -2, -1, 1, 2, 3)) for _ in range(turns))}


def _walked(r: Record) -> tuple:
    at, out = r.pos, []
    for move in r.moves:
        at = (at + move) % len(r.seq)
        out.append(str(at))
    return tuple(out)


KINDS = [
    Kind("ring_direct", "sequences", "L4", "steps", _ring, _ring_steps, _read_ring,
         needs=("nth_symbol", "cyclic_next"), steps=True),
    Kind("ring_multiturn", "sequences", "L4", "bare", _walk, _walked, _read_ring,
         needs=("ring_direct",), turns=True),
]
