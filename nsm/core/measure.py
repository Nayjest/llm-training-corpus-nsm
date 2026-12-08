"""Measure records: which thing is heavier or longer, and the shapes.

    Стіл важчий за стілець. Книжка легша за стілець.
    > Що важче: стіл чи книжка?
    < Стіл.
    > Що з цього найлегше?
    < Книжка.
    > Чи правда, що книжка важча за стіл?
    < Ні.

    Коло не має кутів. Трикутник має три сторони і три кути. Квадрат
    має чотири однакові сторони і чотири кути.
    > Скільки кутів має квадрат?
    < Чотири.
    > Яка фігура має три кути?
    < Трикутник.
    > Чи має коло кути?
    < Ні.

As in the explanation records (core/explain.py), no one acts. A
comparison says two facts about three things — each one heavier or
lighter, longer or shorter than the next — and the answers follow from
them by going on from one to the next: what is heavier of the two never
compared, what is the heaviest or the lightest of the three, is it true
that one is heavier than another (as yes or as no by the record's own
draw). The things are put in the order they have in life, so the text
is never wrong about the world: a bed is heavier than a table, a pencil
longer than a key. A shapes record says what a circle, a triangle and a
square have, and asks how many corners, which shape has so many, and
whether one has corners at all.

The grammar's `measure` section says them: `article` (by gender) and
the `case` of the thing compared with shape a thing, `agree` holds the
comparatives that agree with it («важчий», «довша»), `fact`, `which`,
`most`, `yesno` and `answer` are the frames, with `words` for what a
frame says of a dimension («важче», "heaviest", «pesa más»); `shapes`
are said whole.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from nsm.core.realize import Language, capitalized, direct, opened

ORDERS = {"heavy": ("bed", "table", "chair", "book", "pencil"),   # heaviest first
          "long": ("bed", "table", "pencil", "key")}               # longest first
LESS = {"heavy": "light", "long": "short"}                         # the other way
SHAPES = {"circle": 0, "triangle": 3, "square": 4}                 # corners
VARIANTS = 6              # records per three things or per order of shapes


@dataclass(frozen=True, slots=True)
class Fact:
    word: str             # heavy, light, long, short; for a shape: shape
    a: str                # the thing that is so, or the shape
    b: str = ""           # what it is compared with


@dataclass(frozen=True, slots=True)
class Question:
    kind: str             # which, most, yesno; corners, shape, has
    word: str = ""        # which, most, yesno: heavy, light, long, short
    a: str = ""           # which: one option; yesno: a fact's thing; corners, has: the shape
    b: str = ""           # which: the other option; yesno: the fact's other thing
    yes: bool = True
    n: int = 0            # shape: the number of corners


@dataclass(frozen=True, slots=True)
class Record:
    facts: tuple[Fact, ...]                # in the order the text says them
    questions: tuple[Question, ...]


def dimension(word: str) -> str:
    return word if word in LESS else next(d for d, w in LESS.items() if w == word)


def above(facts) -> set[tuple[str, str, str]]:
    """(dimension, x, y): x is heavier (longer) than y, by the facts and
    going on from one to the next."""
    pairs = {(dimension(f.word), f.a, f.b) if f.word in LESS else (dimension(f.word), f.b, f.a)
             for f in facts if f.b}
    while True:
        more = {(d, x, z) for d, x, y in pairs for d2, y2, z in pairs if d == d2 and y == y2}
        if more <= pairs:
            return pairs
        pairs |= more


def holds(facts, word: str, a: str, b: str) -> bool | None:
    """Whether «a is `word` than b» follows from the facts; None where
    they do not say."""
    d, order = dimension(word), above(facts)
    x, y = (a, b) if word in LESS else (b, a)
    if (d, x, y) in order:
        return True
    if (d, y, x) in order:
        return False
    return None


def _compare(d: str, x: str, y: str, z: str, variant: int) -> Record:
    """x before y before z in life; two facts, each either way round."""
    rng = random.Random(f"measure:{d}:{x}:{y}:{z}:{variant}")
    facts = [Fact(d, p, q) if rng.random() < 0.5 else Fact(LESS[d], q, p)
             for p, q in ((x, y), (y, z))]
    rng.shuffle(facts)
    word = rng.choice((d, LESS[d]))
    options = [x, z]
    rng.shuffle(options)
    most = rng.choice((d, LESS[d]))
    # yes or no drawn first; never a fact the text says word for word
    said = {(f.word, f.a, f.b) for f in facts}
    asked = [(w, p, q) for w in (d, LESS[d]) for p in (x, y, z) for q in (x, y, z)
             if p != q and (w, p, q) not in said]
    yes = rng.random() < 0.5
    w, p, q = rng.choice([t for t in asked if holds(facts, *t) is yes])
    return Record(tuple(facts), (Question("which", word, *options),
                                 Question("most", most),
                                 Question("yesno", w, p, q, yes=yes)))


def _shapes(variant: int) -> Record:
    rng = random.Random(f"measure:shapes:{variant}")
    facts = [Fact("shape", s) for s in SHAPES]
    rng.shuffle(facts)
    counted = [s for s, n in SHAPES.items() if n]
    asked = rng.choice(counted)
    other = next(s for s in counted if s != asked)
    has = rng.choice(("circle", rng.choice(counted)))
    return Record(tuple(facts), (Question("corners", a=asked),
                                 Question("shape", n=SHAPES[other], a=other),
                                 Question("has", a=has, yes=SHAPES[has] > 0)))


def made() -> list[Record]:
    """Every three things in the order of one dimension, and the shapes,
    each in VARIANTS draws; no record twice."""
    out = [_compare(d, *three, v) for d, order in ORDERS.items()
           for three in _threes(order) for v in range(VARIANTS)]
    out += [_shapes(v) for v in range(6 * VARIANTS)]
    return list(dict.fromkeys(out))


def _threes(order: tuple[str, ...]) -> list[tuple[str, str, str]]:
    n = len(order)
    return [(order[i], order[j], order[k]) for i in range(n) for j in range(i + 1, n)
            for k in range(j + 1, n)]


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made()]


def subject(lang: Language, key: str, case: str = "nom") -> str:
    """The thing with the article its gender takes: «стіл», "a table", «la mesa»."""
    word = lang.objects[key]
    article = lang.measure.get("article", {}).get(word["gender"], "")
    return f"{article} {word[case]}".strip()


def sentence(lang: Language, fact: Fact) -> str:
    """«стіл важчий за стілець», «коло не має кутів»."""
    grammar = lang.measure
    if fact.word == "shape":
        return grammar["shapes"][fact.a]["fact"]
    gender = lang.objects[fact.a]["gender"]
    return grammar["fact"].format(a=subject(lang, fact.a), word=grammar["agree"][fact.word][gender],
                                  b=subject(lang, fact.b, grammar.get("case", "nom")))


def answer(lang: Language, r: Record, q: Question) -> str:
    """What the text gives: a thing, a number, a shape, yes or no."""
    grammar = lang.measure
    if q.kind == "which":
        a_is = holds(r.facts, q.word, q.a, q.b)
        return grammar["answer"].format(a=subject(lang, q.a if a_is else q.b))
    if q.kind == "most":
        things = {t for f in r.facts for t in (f.a, f.b)}
        top = next(t for t in things if all(holds(r.facts, q.word, t, o) for o in things - {t}))
        return grammar["answer"].format(a=subject(lang, top))
    if q.kind == "corners":
        return lang.numeral(SHAPES[q.a], grammar.get("corner_gender", "m"), "nom")
    if q.kind == "shape":
        return grammar["shapes"][q.a]["name"]
    return lang.answers["yes"] if q.yes else lang.answers["no"]


def render(lang: Language, r: Record) -> str:
    grammar = lang.measure
    lines = [" ".join(capitalized(lang.fill(sentence(lang, f))) + "." for f in r.facts)]
    for q in r.questions:
        if q.kind == "which":
            ask = grammar["which"].format(word=grammar["words"]["which"][q.word],
                                          a=subject(lang, q.a), b=subject(lang, q.b))
        elif q.kind == "most":
            ask = grammar["most"].format(word=grammar["words"]["most"][q.word])
        elif q.kind == "yesno":       # half asked directly: «Чи стіл важчий за стілець?»
            frame = grammar["yesno"]
            if "yesno_direct" in grammar and direct(r.facts, q.word, q.a, q.b):
                frame = grammar["yesno_direct"]
            gender = lang.objects[q.a]["gender"]
            ask = frame.format(fact=sentence(lang, Fact(q.word, q.a, q.b)), a=subject(lang, q.a),
                               word=grammar["agree"][q.word][gender],
                               b=subject(lang, q.b, grammar.get("case", "nom")))
        else:
            ask = grammar["shapes"][q.a][q.kind]
        lines.append(f"> {opened(lang.fill(ask))}")
        lines.append(f"< {capitalized(lang.fill(answer(lang, r, q))).rstrip('.')}.")
    return "\n".join(lines)
