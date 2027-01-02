"""Sequence records: from cases to a rule, and a case that breaks it.

    Числа йдуть за одним правилом: 3, 7, 11, 15, 19.
    > Яке число буде наступним?
    < 23.
    > Яке число буде на 8-му місці?
    < 31.
    > За яким правилом ідуть ці числа?
    < Кожне наступне число на 4 більше за попереднє.

    Ці числа мали йти за одним правилом, але одне з них записане неправильно: 2, 4, 8, 15, 32, 64.
    > Яке число не відповідає правилу?
    < 15.
    > Яким мало бути це число?
    < 16.
    > За яким правилом мали йти ці числа?
    < Кожне наступне число вдвічі більше за попереднє.

The kinds:

- `numbers`: five numbers by one rule; what comes next, at a later
  place or before the first, and the rule.
- `breaks`: six numbers by one rule, one of them changed; which one,
  what it should be, and the rule.
- `letters`: five letters of the language's alphabet, each one, two or
  three places after (or before) the one before; what comes next and
  before the first, and the rule.
- `pattern`: symbols repeating in groups of two to four; what comes
  next and at a later place, and the rule.

A rule of numbers is found, not assumed: of every rule the records know
(`known`: eight families, each over bounded numbers, every number below
1,000 so no language groups its digits), the ones that give the numbers
shown. A record is made only where exactly one does; for `breaks`, where
exactly one rule gives all the numbers but one, and none gives them all.
A letter's rule is its step from the first letter to the second, a
pattern's the shortest group that repeats; a record is made only where
the rest keep to it.

The grammar's `sequence` section says it: the openings (`numbers`,
`breaks`, `letters`, `signs`, with `{list}`), the questions, and the
rules: `rules` by family, `letter_rules` by step («after2»: two places
after the one before), `groups` for a pattern.
"""

from __future__ import annotations

import functools
import random
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

from nsm.core.realize import Language
from nsm.core import draws

KINDS = ("numbers", "breaks", "letters", "pattern")
# records of each kind: an alphabet gives letters by a step about 80 ways
# (English, 26 letters), so they stay at 60
RECORDS = {"numbers": 240, "breaks": 240, "letters": 60, "pattern": 120}
FAMILIES = ("add", "sub", "double", "triple", "growing", "squares", "sum2", "alternate")
SHOWN = {"numbers": 5, "breaks": 6, "letters": 5}
BELOW = 1000              # every number a record says
SIGNS = ("○", "●", "△", "▲", "□", "■")
UNITS = (2, 3, 4)         # how many symbols a pattern repeats
FAR = 30                  # the furthest place asked of a pattern


@dataclass(frozen=True, slots=True)
class Question:
    kind: str             # next, at, before, rule; odd, fixed
    place: int = 0        # at: counted from 1


@dataclass(frozen=True, slots=True)
class Record:
    kind: str
    shown: tuple[int, ...]                # numbers; letters by place in the alphabet; symbols by place in SIGNS
    questions: tuple[Question, ...] = ()


# --- rules of numbers -------------------------------------------------------

def terms(rule: tuple, n: int) -> tuple[int, ...]:
    """The first n numbers by a rule: its family, then its numbers."""
    family, *p = rule
    if family == "add":
        return tuple(p[0] + i * p[1] for i in range(n))
    if family == "sub":
        return tuple(p[0] - i * p[1] for i in range(n))
    if family in ("double", "triple"):
        return tuple(p[0] * (2 if family == "double" else 3) ** i for i in range(n))
    if family == "growing":           # steps p[1], p[1] + 1, p[1] + 2, …
        return tuple(p[0] + i * p[1] + i * (i - 1) // 2 for i in range(n))
    if family == "squares":
        return tuple((p[0] + i) ** 2 for i in range(n))
    if family == "sum2":
        out = [p[0], p[1]]
        while len(out) < n:
            out.append(out[-1] + out[-2])
        return tuple(out[:n])
    out = [p[0]]                       # alternate: steps p[1], p[2], p[1], …
    while len(out) < n:
        out.append(out[-1] + p[1 + (len(out) - 1) % 2])
    return tuple(out)


@functools.cache
def known() -> tuple[tuple, ...]:
    """Every rule the records know: each family over bounded numbers,
    its first six numbers from 0 to 999."""
    rules = [("add", a, d) for a in range(0, 51) for d in range(2, 13)]
    rules += [("sub", a, d) for a in range(20, 200) for d in range(2, 13)]
    rules += [("double", a) for a in range(1, 32)] + [("triple", a) for a in range(1, 5)]
    rules += [("growing", a, d) for a in range(0, 31) for d in range(1, 6)]
    rules += [("squares", n) for n in range(1, 13)]
    rules += [("sum2", a, b) for a in range(1, 10) for b in range(1, 13)]
    rules += [("alternate", a, d, e) for a in range(0, 31) for d in range(1, 10)
              for e in range(1, 10) if d != e]
    return tuple(r for r in rules if all(0 <= t < BELOW for t in terms(r, 6)))


@functools.cache
def _table(n: int) -> tuple[tuple[tuple, tuple[int, ...]], ...]:
    return tuple((r, terms(r, n)) for r in known())


@functools.cache
def _by_terms(n: int) -> dict[tuple[int, ...], tuple[tuple, ...]]:
    """Keep all rules for a prefix, in the same order as the search table."""
    groups: dict[tuple[int, ...], list[tuple]] = {}
    for rule, shown in _table(n):
        groups.setdefault(shown, []).append(rule)
    return {shown: tuple(rules) for shown, rules in groups.items()}


def fitting(shown: tuple[int, ...]) -> tuple[tuple, ...]:
    """The rules that give these numbers."""
    return _by_terms(len(shown)).get(shown, ())


@functools.cache
def mended(shown: tuple[int, ...]) -> tuple[tuple[tuple, int], ...]:
    """The rules that give all these numbers but one, and its place."""
    out = []
    for r, t in _table(len(shown)):
        off = [i for i in range(len(shown)) if t[i] != shown[i]]
        if len(off) == 1:
            out.append((r, off[0]))
    return tuple(out)


def before(rule: tuple) -> int | None:
    """The number the rule puts before its first, where it has one: a
    whole number, not below 0, with the rule's step as it goes on."""
    family, *p = rule
    if family in ("double", "triple"):
        k = 2 if family == "double" else 3
        value = p[0] // k if p[0] % k == 0 else None
    elif family == "growing":           # the step before one more than the first
        value = p[0] - (p[1] - 1) if p[1] > 1 else None
    elif family == "squares":
        value = (p[0] - 1) ** 2 if p[0] > 1 else None
    else:
        value = {"add": lambda: p[0] - p[1], "sub": lambda: p[0] + p[1],
                 "sum2": lambda: p[1] - p[0], "alternate": lambda: p[0] - p[2]}[family]()
    return value if value is not None and 0 <= value < BELOW else None


# --- letters and symbols ------------------------------------------------------

def step(shown: tuple[int, ...]) -> int | None:
    """A letter record's step, if every letter keeps it: places in the
    alphabet from one letter to the next, below 0 going back."""
    s = shown[1] - shown[0]
    return s if s and all(b - a == s for a, b in zip(shown, shown[1:])) else None


def period(shown: tuple[int, ...]) -> int | None:
    """The shortest group of symbols that repeats, if the symbols show it
    twice over."""
    for p in range(1, len(shown) // 2 + 1):
        if all(shown[i] == shown[i + p] for i in range(len(shown) - p)):
            return p
    return None


# --- the answers ------------------------------------------------------------

def found(r: Record):
    """What the record's shown cases give: a rule of numbers (for
    `breaks`, the rule and the place it is broken), a letter step, a
    pattern's group; None where they give no one rule."""
    if r.kind == "numbers":
        rules = fitting(r.shown)
        return rules[0] if len(rules) == 1 else None
    if r.kind == "breaks":
        near = mended(r.shown)
        return near[0] if len(near) == 1 and not fitting(r.shown) else None
    if r.kind == "letters":
        return step(r.shown)
    p = period(r.shown)
    return r.shown[:p] if p and p > 1 else None


def answer(r: Record, q: Question, size: int = 0):
    """A number, a letter's or a symbol's place, or the rule found
    (`size`: the letters in the alphabet)."""
    rule = found(r)
    if r.kind == "numbers":
        if q.kind == "rule":
            return rule
        if q.kind == "before":
            return before(rule)
        return terms(rule, len(r.shown) + 1 if q.kind == "next" else q.place)[-1]
    if r.kind == "breaks":
        rule, place = rule
        return {"rule": rule, "odd": r.shown[place],
                "fixed": terms(rule, len(r.shown))[place]}[q.kind]
    if r.kind == "letters":
        if q.kind == "rule":
            return rule
        at = r.shown[0] - rule if q.kind == "before" else r.shown[-1] + rule
        return at if 0 <= at < (size or at + 1) else None
    if q.kind == "rule":
        return rule
    return rule[(len(r.shown) if q.kind == "next" else q.place - 1) % len(rule)]


# --- what a record shows and asks ---------------------------------------------

def _least(rng: random.Random, values, given: Counter):
    """Of the values a draw can take, one given least so far."""
    return min(sorted(values, key=str), key=lambda v: (given[v], rng.random()))


def _thirds(rule: tuple) -> dict[str, list[Question]]:
    """What a numbers record can ask third: the number at the seventh or
    eighth place, or before the first, where the rule has it."""
    third = {}
    if at := [Question("at", p) for p in (7, 8) if 0 <= terms(rule, p)[-1] < BELOW]:
        third["at"] = at
    if before(rule) is not None:
        third["before"] = [Question("before")]
    return third


@functools.cache
def _pool(family: str) -> tuple[tuple, ...]:
    """The rules of a family a numbers record can show: no other rule
    gives its five numbers, and it has a third question."""
    return tuple((r, shown) for r, shown in _table(SHOWN["numbers"])
                 if r[0] == family and fitting(shown) == (r,) and _thirds(r))


def _numbers(rng: random.Random, given: dict[str, Counter], seen: set) -> Record:
    """Five numbers; then what comes next, a third question (`_thirds`),
    whichever has been asked less, and the rule."""
    left = {f: [r for r, shown in _pool(f) if shown not in seen] for f in FAMILIES}
    family = _least(rng, [f for f in FAMILIES if left[f]], given["family"])
    rule = rng.choice(left[family])
    third = _thirds(rule)
    kind = _least(rng, third, given["third"])
    given["family"][family] += 1
    given["third"][kind] += 1
    return Record("numbers", terms(rule, SHOWN["numbers"]),
                  (Question("next"), rng.choice(third[kind]), Question("rule")))


def _breaks(rng: random.Random, given: dict[str, Counter], seen: set) -> Record:
    """Six numbers by a rule, the one at a place changed by one to three,
    so that only that rule gives all of them but one; never into another
    term's value, which would leave «which number breaks it» two answers
    («2, 10, 10, 18, 28, 46»)."""
    family = _least(rng, FAMILIES, given["family"])
    place = _least(rng, range(SHOWN["breaks"]), given["place"])
    while True:
        rule = rng.choice([r for r in known() if r[0] == family])
        shown = list(terms(rule, SHOWN["breaks"]))
        shown[place] += rng.choice([d for d in (-3, -2, -1, 1, 2, 3)
                                    if 0 <= shown[place] + d < BELOW])
        r = Record("breaks", tuple(shown))
        if r.shown not in seen and shown.count(shown[place]) == 1 and found(r) == (rule, place):
            break
    given["family"][family] += 1
    given["place"][place] += 1
    return Record("breaks", r.shown, (Question("odd"), Question("fixed"), Question("rule")))


def _letters(rng: random.Random, given: dict[str, Counter], seen: set, size: int) -> Record:
    """Five letters by places in an alphabet of `size` letters, the one
    before the first and the one after the last in it too."""
    n = SHOWN["letters"]
    starts = {s: [tuple(i + k * s for k in range(n)) for i in range(size)
                  if 0 <= i - s < size and 0 <= i + n * s < size] for s in (1, 2, 3, -1, -2, -3)}
    starts = {s: [x for x in xs if x not in seen] for s, xs in starts.items()}
    s = _least(rng, [s for s in starts if starts[s]], given["step"])
    given["step"][s] += 1
    return Record("letters", rng.choice(starts[s]),
                  (Question("next"), Question("before"), Question("rule")))


def _pattern(rng: random.Random, given: dict[str, Counter], seen: set) -> Record:
    """Symbols in a group of two to four, two or three of them, shown
    twice over and some more; the group is the shortest that repeats."""
    unit = _least(rng, UNITS, given["unit"])
    while True:
        signs = rng.sample(range(len(SIGNS)), rng.choice((2, 3)) if unit > 2 else 2)
        group = tuple(rng.choice(signs) for _ in range(unit))
        shown = tuple(group[i % unit] for i in range(2 * unit + rng.randint(1, unit)))
        if shown not in seen and len(set(group)) > 1 and period(shown) == unit:
            break
    given["unit"][unit] += 1
    place = rng.randint(len(shown) + 3, FAR)
    return Record("pattern", shown, (Question("next"), Question("at", place), Question("rule")))


def _draws(size: int) -> Iterator[Record]:
    """`RECORDS` of each kind, no two alike, the families, steps and groups
    drawn in turn, and the places changed or asked spread evenly. Letters
    are places in an alphabet of `size` letters: each language's own, so
    the letters near its end are drawn too."""
    for kind in KINDS:
        given = {name: Counter() for name in ("family", "third", "place", "step", "unit")}
        seen: set[tuple] = set()
        for i in range(RECORDS[kind]):
            rng = draws.rng(f"sequence:{kind}:{i}")
            r = (_letters(rng, given, seen, size) if kind == "letters"
                 else {"numbers": _numbers, "breaks": _breaks,
                       "pattern": _pattern}[kind](rng, given, seen))
            seen.add(r.shown)
            yield r


@functools.cache
def made(size: int = 26) -> tuple[Record, ...]:
    return tuple(_draws(size))


def iter_records(lang: Language) -> Iterator[tuple[Record, str]]:
    for r in _draws(len(lang.words["alphabet"])):
        yield r, render(lang, r)


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made(len(lang.words["alphabet"]))]


# --- the text ---------------------------------------------------------------

def letter(lang: Language, i: int) -> str:
    return lang.words["alphabet"][i].upper()


def listed(lang: Language, r: Record) -> str:
    if r.kind == "pattern":
        return " ".join(SIGNS[i] for i in r.shown)
    if r.kind == "letters":
        return ", ".join(letter(lang, i) for i in r.shown)
    return ", ".join(map(str, r.shown))


def rule_text(lang: Language, r: Record, rule) -> str:
    g = lang.sequence
    if r.kind == "letters":
        return g["letter_rules"][f"{'after' if rule > 0 else 'before'}{abs(rule)}"]
    if r.kind == "pattern":
        return g["groups"].format(n=len(rule), unit=" ".join(SIGNS[i] for i in rule))
    family, *p = rule
    slots = {}
    if family in ("add", "sub"):
        slots = {"d": p[1]}
    elif family in ("growing", "squares"):     # the first three steps, or numbers squared
        slots = dict(zip("abc", range(p[-1], p[-1] + 3)))
    elif family == "alternate":
        slots = {"a": p[1], "b": p[2]}
    return g["rules"][family].format(**slots)


def ask(lang: Language, r: Record, q: Question) -> str:
    g = lang.sequence
    key = {"numbers": "", "breaks": "", "letters": "letter_", "pattern": "sign_"}[r.kind] + q.kind
    if r.kind == "breaks" and q.kind == "rule":
        key = "broken_rule"
    return lang.fill(g[key].format(n=q.place))


def said(lang: Language, r: Record, q: Question, value) -> str:
    if q.kind == "rule":
        return lang.fill(rule_text(lang, r, value))
    if r.kind == "letters":
        return f"{letter(lang, value)}."
    if r.kind == "pattern":
        return f"{SIGNS[value]}."
    return f"{value}."


def opening(lang: Language, r: Record) -> str:
    key = {"pattern": "signs"}.get(r.kind, r.kind)
    return lang.fill(lang.sequence[key].format(list=listed(lang, r)))


def render(lang: Language, r: Record) -> str:
    out = [opening(lang, r)]
    for q in r.questions:
        out.append(f"> {ask(lang, r, q)}")
        out.append(f"< {said(lang, r, q, answer(r, q, len(lang.words['alphabet'])))}")
    return "\n".join(out)
