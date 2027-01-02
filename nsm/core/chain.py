"""City chain records: cities named in turn, each from the last letter of
the one before, and what follows from the chain.

    Двоє грають у міста: вони по черзі називають місто, яке починається
    з тієї літери, якою закінчується попереднє. Якщо назва закінчується
    на «ь», беруть літеру перед ним. Те саме місто не можна називати
    двічі. Вони назвали такі міста, одне за одним: Тернопіль, Луцьк,
    Київ, Вінниця.
    > Чи всі міста назвали за правилами?
    < Так.
    > З якої літери має починатися наступне місто?
    < Я.
    > Яке місто можна назвати наступним: Ялта, Рим чи Вінниця?
    < Ялта.

The second game of the `game` record (core/game.py). Two people name
cities of the language's own list (grammar `game.chain.cities`, in its
spelling), three to five of them. A city keeps the rules when it starts
with the letter the one before ends with and was not named before; a
letter is compared as the word records compare it (`words.same`: a
Spanish «á» is «a»), and the language's `skip` letters at a name's end
are passed over («Тернопіль» ends with «л»). Half of the chains keep the
rules: the record asks for the letter the next city starts with and
which of three cities can come next — one starts with that letter, and
of the others one starts with it too but was named already, where the
chain has such a city. The rest
break them once, by a city that starts with another letter or by a city
named again, and the chain goes on by the rules from there: the record
asks which city broke them (a chain broken twice would have two answers,
and none is made). Half of the records say the rules; a language whose
readers do not know the game has no `play` line (en, es), and its
records always say them. A solver
gives every answer, and `nsm.validate` reads the cities back from the
text and solves the chain again.

The grammar's `game.chain` says it: `rules` or `play` (where there is
one) open a record,
`named` lists the cities, `kept`, `broken`, `letter` and `city` ask.
"""

from __future__ import annotations

from dataclasses import dataclass

from nsm.core.realize import Language
from nsm.core import draws

KEPT = 80                 # chains that keep the rules
WRONG = 40                # chains with a city from another letter
TWICE = 40                # chains with a city named again
SHORTEST, LONGEST = 3, 5  # cities in a chain
RULE = 0.5                # how often the text says the rules
TRIES = 100_000


@dataclass(frozen=True, slots=True)
class Chain:
    cities: tuple[str, ...]       # in the order named
    rule: bool                    # the text says the rules
    offered: tuple[str, ...] = () # three cities offered as the next; () if the chain breaks


def letters(lang: Language, name: str) -> list[str]:
    """A name's letters, lower-case, each as the alphabet counts it."""
    same = lang.words.get("same", {})
    return [same.get(c, c) for c in name.lower() if c.isalpha()]


def first(lang: Language, name: str) -> str:
    return letters(lang, name)[0]


def last(lang: Language, name: str) -> str:
    """The letter the next city starts with: «Тернопіль» gives «л»."""
    found, skip = letters(lang, name), lang.game["chain"].get("skip", "")
    while found[-1] in skip:
        found.pop()
    return found[-1]


def breaks(lang: Language, cities) -> list[int]:
    """Where the rules break: every city that does not start with the
    letter the one before ends with, or was named before."""
    return [i for i in range(1, len(cities))
            if cities[i] in cities[:i] or first(lang, cities[i]) != last(lang, cities[i - 1])]


def broken(lang: Language, cities) -> int | None:
    """Where the rules break first; None if no city breaks them."""
    return next(iter(breaks(lang, cities)), None)


def fits(lang: Language, cities, city: str) -> bool:
    """Whether `city` can be named next."""
    return city not in cities and first(lang, city) == last(lang, cities[-1])


def asked(r: Chain) -> tuple[str, ...]:
    """A chain that keeps the rules has cities offered as the next."""
    return ("kept", "letter", "city") if r.offered else ("kept", "broken")


def answer(lang: Language, cities, kind: str, offered=()) -> str | bool | None:
    """What the chain gives: yes or no, a city, a letter; None where it
    gives none, or more than one city broke the rules."""
    at = broken(lang, cities)
    if kind == "kept":
        return at is None
    if kind == "broken":
        found = breaks(lang, cities)
        return cities[found[0]] if len(found) == 1 else None
    if at is not None:
        return None
    if kind == "letter":
        return last(lang, cities[-1]).upper()
    fit = [c for c in offered if fits(lang, cities, c)]
    return fit[0] if len(fit) == 1 else None


def made(lang: Language) -> list[Chain]:
    """KEPT chains by the rules, each with three cities offered as the
    next, then WRONG and TWICE chains broken once; every chain once."""
    rng = draws.rng(f"game:chain:{lang.code}")
    names = lang.game["chain"]["cities"]
    after = {c: [d for d in names if first(lang, d) == last(lang, c)] for c in names}

    def grow(chain: list[str], n: int) -> list[str] | None:
        """The chain named on by the rules to n cities, or None."""
        while len(chain) < n:
            choices = [d for d in after[chain[-1]] if d not in chain]
            if not choices:
                return None
            chain = chain + [rng.choice(choices)]
        return chain

    def kept(n: int) -> Chain | None:
        chain = grow([rng.choice(names)], n)
        if not chain:
            return None
        need = last(lang, chain[-1])
        fit = [d for d in after[chain[-1]] if d not in chain]
        again = [c for c in chain if first(lang, c) == need]
        other = [d for d in names if d not in chain and first(lang, d) != need]
        if not fit:
            return None
        offered = [rng.choice(fit)] + ([rng.choice(again)] if again else [])
        offered += rng.sample([d for d in other if d not in offered], 3 - len(offered))
        rng.shuffle(offered)
        return Chain(tuple(chain), False, tuple(offered))

    def wrong(n: int) -> Chain | None:
        k = rng.randint(1, n - 1)
        chain = grow([rng.choice(names)], k)
        if not chain:
            return None
        other = [d for d in names if d not in chain and first(lang, d) != last(lang, chain[-1])]
        chain = grow(chain + [rng.choice(other)], n)
        return Chain(tuple(chain), False) if chain else None

    def twice(n: int) -> Chain | None:
        k = rng.randint(2, n - 1)
        chain = grow([rng.choice(names)], k)
        if not chain:
            return None
        again = [c for c in chain[:-1] if first(lang, c) == last(lang, chain[-1])]
        if not again:
            return None
        chain = grow(chain + [rng.choice(again)], n)
        return Chain(tuple(chain), False) if chain else None

    out, seen = [], set()
    for make, wanted in ((kept, KEPT), (wrong, WRONG), (twice, TWICE)):
        found = 0
        for _ in range(TRIES):
            if found == wanted:
                break
            r = make(rng.randint(SHORTEST, LONGEST))
            if r and r.cities not in seen:
                seen.add(r.cities)
                out.append(Chain(r.cities, rng.random() < RULE, r.offered))
                found += 1
    return out


def records(lang: Language) -> list[tuple[Chain, str]]:
    return [(r, render(lang, r)) for r in made(lang)]


def opening(lang: Language, r: Chain) -> str:
    """The game (with its rules, by the record's draw), then the cities."""
    g = lang.game["chain"]
    named = g["named"].format(cities=", ".join(r.cities))
    return lang.fill(f"{g['rules' if r.rule or 'play' not in g else 'play']} {named}")


def ask(lang: Language, r: Chain, kind: str) -> str:
    g = lang.game["chain"]
    if kind == "city":
        a, b, c = r.offered
        return lang.fill(g["city"].format(a=a, b=b, c=c))
    return lang.fill(g[kind])


def said(lang: Language, value: str | bool) -> str:
    """An answer in words: yes or no, a letter, a city."""
    if isinstance(value, bool):
        return lang.answers["yes" if value else "no"]
    return f"{value}."


def render(lang: Language, r: Chain) -> str:
    lines = [opening(lang, r)]
    for kind in asked(r):
        lines.append(f"> {ask(lang, r, kind)}")
        lines.append(f"< {said(lang, answer(lang, r.cities, kind, r.offered))}")
    return "\n".join(lines)
