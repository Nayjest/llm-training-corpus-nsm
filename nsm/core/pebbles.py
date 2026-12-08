"""Pebble records: two take turns taking one, two or three pebbles from a
table, and whoever takes the last one wins; the winning move is found by
search.

    Оксана і Марко грають у камінці: по черзі беруть зі столу один, два
    або три камінці. Виграє той, хто візьме останній камінець. На столі
    лежить 13 камінців. Починає Марко. Марко бере 2 камінці. Оксана бере
    3 камінці.
    > Скільки камінців лишилося на столі?
    < 8.
    > Хто ходить тепер?
    < Марко.
    > Чи може Марко виграти, хай що робитиме Оксана?
    < Ні.
    > Хто виграє, якщо ніхто не помилиться?
    < Оксана.

The third game of the `game` record (core/game.py), and a strategy: a
search over every move tells whether the one to move wins however the
other plays (`wins`), and with which move (`winning`). Two people of the
language's names play; one starts, and the record tells the moves made
so far, none to five of them, or a whole game. A game still on asks how
many pebbles are left and who moves (when moves were told), whether
that one can win whatever the other does (yes or no, half each), and
then how many to take to win, or, where no move wins, who wins if nobody
makes a mistake. A game over asks who won. Who wins follows from the
rules alone, so a game before its first move or told to its end always
says them; a game in play says them in half of the records, and
without them asks only how many pebbles are left and who moves. Numbers are written as digits, the word for a pebble taking the
form the number's plural category asks (`history.plural`). The solver
gives every answer, and `nsm.validate` reads the names and the numbers
back from the text and searches again.

The grammar's `game.pebbles` says it: `rules` or `play` open a record,
`pile` and `takes` (by plural category) and `starts` tell it, `remain`,
`turn`, `can_win`, `take`, `best` and `winner` ask.
"""

from __future__ import annotations

import functools
import random
from dataclasses import dataclass

from nsm.core.history import plural
from nsm.core.realize import Language

TAKE = (1, 2, 3)            # pebbles one may take at a time
PILES = range(5, 41)        # pebbles on the table at the start
ENDED = range(5, 13)        # ... of a game told to its end
MOVES = 5                   # moves told at most in a game still on
START, PLAYED, OVER = 40, 140, 60
PEOPLE = 50                 # names a record draws from (names.yaml, by index)
RULE = 0.5                  # how often a game in play says the rules


@dataclass(frozen=True, slots=True)
class Record:
    pile: int                     # pebbles on the table at the start
    people: tuple[int, int]       # the two players, as names.yaml indices
    first: int                    # which of them starts: 0 or 1
    moves: tuple[int, ...]        # pebbles taken, move by move
    rule: bool                    # the text says the rules


@functools.cache
def wins(n: int) -> bool:
    """Whether the one to move with n pebbles on the table wins however
    the other plays: some move leaves the other a pile they lose on. With
    none left, the other took the last one."""
    return any(not wins(n - k) for k in TAKE if k <= n)


def winning(n: int) -> list[int]:
    """The moves that win from n pebbles: those that leave a losing pile."""
    return [k for k in TAKE if k <= n and not wins(n - k)]


def left(r: Record) -> int:
    return r.pile - sum(r.moves)


def mover(r: Record, i: int | None = None) -> int:
    """Which of the two makes move i (by default the next one)."""
    return (r.first + (len(r.moves) if i is None else i)) % 2


def asked(r: Record) -> tuple[str, ...]:
    if left(r) == 0:
        return ("winner",)
    told = ("remain", "turn") if r.moves else ()
    if not r.rule:              # who wins is not in a text without the rules
        return told
    return (*told, "can_win", "take" if wins(left(r)) else "best")


def answer(r: Record, kind: str) -> int | bool | None:
    """What the game gives: a number of pebbles, yes or no, or a player
    (0 or 1); None where it gives none."""
    n = left(r)
    if kind == "winner":
        return mover(r, len(r.moves) - 1) if n == 0 and r.moves else None
    if n == 0:
        return None
    if kind == "remain":
        return n
    if kind == "turn":
        return mover(r)
    if kind == "can_win":
        return wins(n)
    if kind == "take":
        found = winning(n)
        return found[0] if len(found) == 1 else None
    return mover(r) if wins(n) else 1 - mover(r)      # best


def legal(r: Record) -> bool:
    """Every move takes one to three of the pebbles there are, and none
    comes after the last one is taken."""
    n = r.pile
    for k in r.moves:
        if n == 0 or k not in TAKE or k > n:
            return False
        n -= k
    return True


def made() -> list[Record]:
    """START games before the first move, PLAYED with one to MOVES moves
    made, each half with a win for the one to move, and OVER games told
    to their end, each player winning half; every game once."""
    rng = random.Random("game:pebbles")
    out, seen = [], set()

    def draw(piles, moves: int, until_end: bool) -> Record:
        pile, done = rng.choice(piles), []
        while (len(done) < moves or until_end) and pile - sum(done):
            done.append(rng.choice([k for k in TAKE if k <= pile - sum(done)]))
        return Record(pile, tuple(rng.sample(range(PEOPLE), 2)), rng.randrange(2),
                      tuple(done), rng.random() < RULE or not moves or until_end)

    def keep(wanted: int, make, half) -> None:
        found = {True: 0, False: 0}
        while sum(found.values()) < wanted:
            r = make()
            key = (r.pile, r.people, r.first, r.moves)
            if key in seen or found[half(r)] >= wanted // 2:
                continue
            seen.add(key)
            found[half(r)] += 1
            out.append(r)

    def played() -> Record:
        r = draw(PILES, rng.randint(1, MOVES), False)
        return r if left(r) else played()

    keep(START, lambda: draw(PILES, 0, False), lambda r: wins(left(r)))
    keep(PLAYED, played, lambda r: wins(left(r)))
    keep(OVER, lambda: draw(ENDED, 0, True), lambda r: answer(r, "winner") == r.first)
    return out


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made()]


def person(lang: Language, i: int) -> str:
    return lang.names[i % len(lang.names)]["name"]


def players(lang: Language, r: Record) -> tuple[str, str]:
    return person(lang, r.people[0]), person(lang, r.people[1])


def opening(lang: Language, r: Record) -> str:
    """The players (with the rules, by the record's draw), the pebbles on
    the table, who starts, and every move made."""
    g = lang.game["pebbles"]
    a, b = players(lang, r)
    who = (a, b)
    told = [g["rules" if r.rule else "play"].format(a=a, b=b),
            g["pile"][plural(lang.code, r.pile)].format(n=r.pile),
            g["starts"].format(p=who[r.first])]
    told += [g["takes"][plural(lang.code, k)].format(p=who[mover(r, i)], n=k)
             for i, k in enumerate(r.moves)]
    return lang.fill(" ".join(told))


def ask(lang: Language, r: Record, kind: str) -> str:
    who = players(lang, r)
    return lang.fill(lang.game["pebbles"][kind].format(p=who[mover(r)], q=who[1 - mover(r)]))


def said(lang: Language, r: Record, kind: str, value) -> str:
    """An answer in words: yes or no, a number, a player's name."""
    if isinstance(value, bool):
        return lang.answers["yes" if value else "no"]
    if kind in ("winner", "turn", "best"):
        return f"{players(lang, r)[value]}."
    return f"{value}."


def render(lang: Language, r: Record) -> str:
    lines = [opening(lang, r)]
    for kind in asked(r):
        lines.append(f"> {ask(lang, r, kind)}")
        lines.append(f"< {said(lang, r, kind, answer(r, kind))}")
    return "\n".join(lines)
