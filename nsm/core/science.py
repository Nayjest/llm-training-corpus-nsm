"""Science records: what is alive, what a thing is made of, and why.

    Кіт живий. М'яч неживий. Усе живе росте, а неживе не росте. Усе
    живе потребує води, а неживе — ні.
    > Чому кіт росте?
    < Бо кіт живий, а все живе росте.
    > Чи потребує м'яч води?
    < Ні.

    Олівець зроблений із дерева. Ключ зроблений із металу. Дерево плаває.
    Метал тоне.
    > З чого зроблений олівець?
    < З дерева.
    > Чому ключ тоне?
    < Бо ключ зроблений із металу, а метал тоне.
    > Чи тоне олівець?
    < Ні.

As in the explanation records (core/explain.py), no one acts: a record
says what two things are — alive or not, made of what — and general
rules about that, and every answer follows from what the text says.
"Why" goes from a thing through what it is to the rule. "Is it true"
is answered by a rule or by its opposite (what floats does not sink),
as yes or as no by the record's own draw, so «так» is no better a guess
than «ні»; a thing whose material the rules say nothing more about is
not asked about.

Facts and rules are language-neutral ids; the world's things,
materials and rules are in core/facts/science.yaml, and core/infer.py
joins the facts. The grammar's `science`
section says them: `article` (by gender) and `agree` (words that agree
with the thing: «живий», «зроблена») shape a thing, `alive`,
`not_alive` and `made_of` say a fact, `traits` and `behaves` the
rules, each with the `clause` and `ask` forms a question takes;
`why`, `because`, `yesno`, `what` and `what_answer` are the frames.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from functools import cache

from nsm.core import infer
from nsm.core.realize import Language, capitalized

WORLD = infer.domain("science")
RULES = infer.rules("science")
ALIVE = tuple(WORLD["alive"])
NOT_ALIVE = tuple(WORLD["not_alive"])
TRAITS = tuple(WORLD["traits"])          # what every living thing does or needs
MADE_OF: dict[str, str] = WORLD["made_of"]
BEHAVES: dict[str, str] = WORLD["behaves"]
OPPOSITE = RULES.opposite["does"]
VARIANTS = 4              # records per pair of things: other orders and questions drawn


@dataclass(frozen=True, slots=True)
class Fact:
    kind: str             # alive, not_alive, made_of, trait, behaves
    thing: str = ""       # alive, not_alive, made_of: the object
    what: str = ""        # made_of: the material; trait: the trait; behaves: the material


@dataclass(frozen=True, slots=True)
class Question:
    kind: str             # why, yesno, what
    thing: str
    what: str = ""        # why, yesno: a trait or a behaviour
    yes: bool = True


@dataclass(frozen=True, slots=True)
class Record:
    facts: tuple[Fact, ...]                # in the order the text says them
    questions: tuple[Question, ...]


def means(f: Fact) -> tuple[infer.Fact, ...]:
    """The facts of core/infer.py a sentence says: a trait is done by
    everything alive and by nothing that is not."""
    if f.kind in ("alive", "not_alive"):
        return (("is", f.thing, f.kind),)
    if f.kind == "made_of":
        return (("made_of", f.thing, f.what),)
    if f.kind == "trait":
        return (("does", "alive", f.what), ("not does", "not_alive", f.what))
    return (("does", f.what, BEHAVES[f.what]),)


@cache
def known(facts: tuple[Fact, ...]) -> frozenset[infer.Fact]:
    """What the facts say, and what follows from them."""
    return infer.closure((t for f in facts for t in means(f)), RULES)


def holds(facts, thing: str, what: str) -> bool | None:
    """Whether the facts make `thing` do `what` — a trait or a behaviour;
    None where they say nothing about it."""
    return infer.holds(known(tuple(facts)), "does", thing, what)


def _yesno(rng: random.Random, facts, asked: list[tuple[str, str]]) -> Question:
    """The answer drawn first, then a question with it, so yes and no
    come about equally often."""
    yes = rng.random() < 0.5
    thing, what = rng.choice([q for q in asked if holds(facts, *q) is yes] or asked)
    return Question("yesno", thing, what, yes=bool(holds(facts, thing, what)))


def _alive(a: str, b: str, variant: int) -> Record:
    """A living thing and a thing that is not alive, both traits, a why
    about the living one and an is-it-true about either."""
    rng = random.Random(f"science:alive:{a}:{b}:{variant}")
    things = [Fact("alive", a), Fact("not_alive", b)]
    rules = [Fact("trait", what=t) for t in TRAITS]
    rng.shuffle(things)
    rng.shuffle(rules)
    facts = tuple(things + rules)
    why = rng.choice(TRAITS)
    # never the why again as a yes-no: «Чому кіт росте? … Чи росте кіт?»
    yesno = _yesno(rng, facts, [(t, w) for t in (a, b) for w in TRAITS if (t, w) != (a, why)])
    return Record(facts, (Question("why", a, why), yesno))


def _made(a: str, b: str, variant: int) -> Record:
    """Two things of different materials, what each does, what one is
    made of, why the other does what it does, and is it true that one
    of them floats or sinks."""
    rng = random.Random(f"science:made:{a}:{b}:{variant}")
    things = [Fact("made_of", t, MADE_OF[t]) for t in (a, b)]
    rules = [Fact("behaves", what=MADE_OF[t]) for t in (a, b)]
    rng.shuffle(things)
    rng.shuffle(rules)
    facts = tuple(things + rules)
    first = rng.choice((a, b))
    # with one thing that floats or sinks, the why is about the other, so
    # the yes-no about this one can be either: «Чи тоне олівець?»
    swims = [t for t in (a, b) if BEHAVES[MADE_OF[t]] in OPPOSITE]
    if len(swims) == 1:
        first = swims[0]
    other = b if first == a else a
    questions = [Question("what", first), Question("why", other, BEHAVES[MADE_OF[other]])]
    # a thing that floats or sinks, and never the why again as a yes-no
    asked = [(t, w) for t in (a, b) if BEHAVES[MADE_OF[t]] in OPPOSITE
             for w in sorted(OPPOSITE) if (t, w) != (other, BEHAVES[MADE_OF[other]])]
    questions.append(_yesno(rng, facts, asked))
    return Record(facts, tuple(questions))


def made() -> list[Record]:
    """Every pair of a living thing and a thing that is not alive, and
    every pair of things of two materials one of which floats or sinks,
    each in VARIANTS draws; no record twice."""
    out = [_alive(a, b, v) for a in ALIVE for b in NOT_ALIVE for v in range(VARIANTS)]
    things = list(MADE_OF)
    out += [_made(a, b, v) for i, a in enumerate(things) for b in things[i + 1:]
            if MADE_OF[a] != MADE_OF[b]
            and OPPOSITE.keys() & {BEHAVES[MADE_OF[a]], BEHAVES[MADE_OF[b]]}
            for v in range(VARIANTS)]
    return list(dict.fromkeys(out))


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made()]


def thing(lang: Language, key: str) -> dict[str, str]:
    """The thing as a subject, with the words that agree with it."""
    grammar = lang.science
    word = lang.objects[key]
    article = grammar.get("article", {}).get(word["gender"], "")
    agree = {k: forms[word["gender"]] for k, forms in grammar.get("agree", {}).items()}
    return {"thing": f"{article} {word['nom']}".strip(), **agree}


def sentence(lang: Language, fact: Fact) -> str:
    """«кіт живий», «олівець зроблений із дерева», «усе живе росте, а
    неживе не росте», «дерево плаває»."""
    grammar = lang.science
    if fact.kind == "trait":
        return grammar["traits"][fact.what]["rule"]
    if fact.kind == "behaves":
        material = grammar["materials"][fact.what]
        return grammar["behaves"][BEHAVES[fact.what]]["rule"].format(material=material["name"])
    slots = thing(lang, fact.thing)
    if fact.kind == "made_of":
        return grammar["made_of"].format(**slots, **{"from": grammar["materials"][fact.what]["from"]})
    return grammar[fact.kind].format(**slots)


def _frame(lang: Language, key: str, what: str, form: str) -> str:
    """A trait's or a behaviour's `clause` or `ask` for one thing."""
    grammar = lang.science
    table = grammar["traits"] if what in TRAITS else grammar["behaves"]
    return table[what][form].format(**thing(lang, key))


def whys() -> list[tuple[str, str]]:
    """Every thing and what it does that a «why» can be asked of: a living
    thing and a trait, a thing and what its material does."""
    return ([(t, trait) for t in ALIVE for trait in TRAITS]
            + [(t, BEHAVES[m]) for t, m in MADE_OF.items()])


def why(lang: Language, key: str, what: str) -> tuple[str, str]:
    """«Чому кіт росте?» and «Бо кіт живий, а все живе росте», as the
    grammar says them, unfilled."""
    grammar = lang.science
    ask = grammar["why"].format(clause=_frame(lang, key, what, "clause"),
                                ask=_frame(lang, key, what, "ask"))
    if what in TRAITS:
        first = sentence(lang, Fact("alive", key))
        second = grammar["traits"][what]["yes"]
    else:
        material = MADE_OF[key]
        first = sentence(lang, Fact("made_of", key, material))
        second = sentence(lang, Fact("behaves", what=material))
    return ask, grammar["because"].format(first=first, second=second)


def render(lang: Language, r: Record) -> str:
    grammar = lang.science
    lines = [" ".join(capitalized(lang.fill(sentence(lang, f))) + "." for f in r.facts)]
    for q in r.questions:
        if q.kind == "why":
            ask, said = why(lang, q.thing, q.what)
        elif q.kind == "yesno":
            ask = grammar["yesno"].format(ask=_frame(lang, q.thing, q.what, "ask"))
            said = lang.answers["yes"] if q.yes else lang.answers["no"]
        else:
            ask = grammar["what"].format(**thing(lang, q.thing))
            said = grammar["what_answer"].format(
                **grammar["materials"][MADE_OF[q.thing]])
        lines.append(f"> {capitalized(lang.fill(ask))}")
        lines.append(f"< {capitalized(lang.fill(said)).rstrip('.')}.")
    return "\n".join(lines)
