"""Logic records: what follows from what is said, and what does not.

    Відповідай лише на підставі сказаного: якщо з нього не випливає ні «так», ні «ні», відповідь — «невідомо».
    Кожен, хто ходить до музичної школи, грає у футбольній команді. Оля ходить до музичної школи. Петро не грає у футбольній команді. Іван грає у футбольній команді.
    > Чи грає Оля у футбольній команді?
    < Так.
    > Чи ходить Петро до музичної школи?
    < Ні.
    > Чи ходить Іван до музичної школи?
    < Невідомо.

As in the grid records (core/grid.py), no one acts: a record says one
or two general statements about people, «кожен, хто…», «ніхто з тих,
хто…», «деякі з тих, хто…», and one fact about each of a few named
people, then asks what follows: of a person, «Чи вчиться Іван у цій
школі?», or of everyone, «Чи правда, що ніхто з тих, хто…?». The answer
is «так», «ні», or «невідомо» where what is said decides neither. Half
of the records first say so. The kinds:

- `all`: everyone who p q; three people: p gives q (yes), not q gives
  not p (no), q or not p decide nothing (unknown).
- `none`: nobody who p q; two people, and a question of everyone: the
  same the other way round (yes), everyone who p q (no).
- `chain`: two statements joined by their middle: everyone who p q, and
  everyone (or nobody) who q r; two people, and a question of everyone.
- `some`: some of those who p q, and everyone (or nobody) who q r; two
  people, and a question of everyone: some of those who p r (or do not).

A person is something only of the predicates (`PREDICATES`): goes to a
music school, plays on a football team, has a dog. What they are is a
type, the set of predicates true of them. A statement about everyone allows only
some types (everyone who p q: no type with p and without q). Some type
among those allowed must be there for each statement about some, for
each person, of their facts, and for each predicate the record names:
a text that says «everyone who goes to a music school…» says that someone
does. So what is said decides a question exactly: of a person, yes if
every type they may have says yes; of everyone, yes if no allowed type
breaks it, no if something that must be there breaks it (`answer`). The
world holds more people than are named: «невідомо» is the answer where
someone unnamed could be either. «Some» is not asked where «all» is
true, as a reader may take «some» to mean «not all».

The grammar's `logic` section says it: `rule`, the general statements
`all`, `none`, `some`, `some_not`, a person's facts `is`, `is_not`, a
question of everyone `everyone`, and `predicates`, each in the forms
the templates take: `sg` (goes), `pl` (go), `neg` (does not go), `negpl`
(do not go), `ask` (Does {name} go…?). A predicate is said in more ways
than one (`forms`, read by `words`): another verb («мешкає біля моря»,
«тримає собаку»), another construction ("is an early riser", "can speak
French"), or a sentence of its own for a person's fact, possessive or
with the place first («У Івана є собака», «Біля моря живе Оксана»).
Each fact, statement and question draws its form apart from the rest of
the record (`_worded`), so a question often asks in other words than the
fact it asks of. `nsm.validate` reads the statements, the facts and the
questions back from the text, in any form, and answers again.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace

from nsm.core import together
from nsm.core.names import PEOPLE
from nsm.core.realize import Language, capitalized

KINDS = ("all", "none", "chain", "some")
RECORDS = 60              # records of each kind
RULE = 0.5                # how often a record says its rule first
ENDS = 0.7                # how often a question of everyone joins the ends
PREDICATES = ("school", "team", "choir", "dog", "read", "french", "town", "early")
UNIVERSAL = ("all", "none")
EXISTENTIAL = ("some", "some_not")
FORMS = UNIVERSAL + EXISTENTIAL
SAID = ("sg", "pl", "neg", "negpl", "ask")     # the forms a predicate is said in


@dataclass(frozen=True, slots=True)
class Says:
    """A statement about people: everyone who p q (`all`), nobody who p
    q (`none`), some of those who p q (`some`), some of those who p do
    not q (`some_not`)."""
    form: str
    p: str
    q: str
    wording: int = 0              # the form both predicates are said in (`words`)


@dataclass(frozen=True, slots=True)
class Fact:
    who: int                      # the person, by place in the record's people
    pred: str
    yes: bool
    form: int = 0                 # the form the predicate is said in (`words`)


@dataclass(frozen=True, slots=True)
class Question:
    who: int = -1                 # a person; -1: a question of everyone
    pred: str = ""
    says: Says | None = None
    form: int = 0                 # the form the predicate is asked in (`words`)


@dataclass(frozen=True, slots=True)
class Record:
    kind: str
    rule: bool
    people: tuple[int, ...]       # the names, by place in the language's names
    premises: tuple[Says, ...]
    facts: tuple[Fact, ...]
    questions: tuple[Question, ...] = ()


# --- what follows ----------------------------------------------------------

def predicates(r: Record) -> tuple[str, ...]:
    """The predicates a record names, in the order it names them."""
    found = [x for s in r.premises for x in (s.p, s.q)] + [f.pred for f in r.facts]
    return tuple(dict.fromkeys(found))


def _has(t: int, preds: tuple[str, ...], p: str) -> bool:
    return bool(t >> preds.index(p) & 1)


def holds(s: Says, t: int, preds: tuple[str, ...]) -> bool:
    """Whether a type is as a statement says: for one about everyone,
    that it does not break it; for one about some, that it shows it."""
    p, q = _has(t, preds, s.p), _has(t, preds, s.q)
    if s.form == "all":
        return not p or q
    if s.form == "none":
        return not (p and q)
    return p and (q if s.form == "some" else not q)


def _world(r: Record, preds: tuple[str, ...]) -> tuple[list[int], list[list[int]]]:
    """The types the statements about everyone allow, and the types
    each thing that must be there may have: a witness of each statement
    about some, someone of each predicate, then each person."""
    allowed = [t for t in range(2 ** len(preds))
               if all(holds(s, t, preds) for s in r.premises if s.form in UNIVERSAL)]
    slots = [[t for t in allowed if holds(s, t, preds)]
             for s in r.premises if s.form in EXISTENTIAL]
    slots += [[t for t in allowed if _has(t, preds, p)] for p in preds]
    for i in range(len(r.people)):
        said = [f for f in r.facts if f.who == i]
        slots.append([t for t in allowed if all(_has(t, preds, f.pred) == f.yes for f in said)])
    return allowed, slots


def consistent(r: Record) -> bool:
    """Something can be as the record says."""
    return all(_world(r, predicates(r))[1])


def answer(r: Record, q: Question) -> bool | None:
    """True, False, or None where what is said decides neither."""
    named = (q.pred,) if q.who >= 0 else (q.says.p, q.says.q)
    preds = tuple(dict.fromkeys(predicates(r) + named))
    allowed, slots = _world(r, preds)
    if q.who >= 0:
        may = slots[len(slots) - len(r.people) + q.who]
        said = {_has(t, preds, q.pred) for t in may}
        return said.pop() if len(said) == 1 else None
    s = q.says
    if s.form in UNIVERSAL:
        if all(holds(s, t, preds) for t in allowed):
            return True
        return False if any(not any(holds(s, t, preds) for t in slot) for slot in slots) else None
    if any(all(holds(s, t, preds) for t in slot) for slot in slots):
        return True
    return False if not any(holds(s, t, preds) for t in allowed) else None


# --- what a record says and asks ------------------------------------------

def _of_person(r: Record, i: int) -> list[Question]:
    """Of a person, each predicate the record names but says nothing of
    about them."""
    said = {f.pred for f in r.facts if f.who == i}
    return [Question(i, p) for p in predicates(r) if p not in said]


def _of_everyone(r: Record) -> list[Question]:
    """Of everyone, each statement over two of the record's predicates
    that it does not say; «some» not where «all» is true."""
    preds, found = predicates(r), []
    for form in FORMS:
        for p in preds:
            for q in preds:
                s = Says(form, p, q)
                if p == q or s in r.premises:
                    continue
                if form in EXISTENTIAL:
                    every = Says("all" if form == "some" else "none", p, q)
                    if answer(r, Question(says=every)) is True:
                        continue
                found.append(Question(says=s))
    return found


def _least(rng: random.Random, values, given: Counter):
    """Of the answers a question can get, one the kind has given least."""
    return min(sorted(values, key=str), key=lambda v: (given[v], rng.random()))


def _pick(rng: random.Random, r: Record, groups: list[list[Question]],
          given: dict[bool, Counter]) -> list[Question]:
    """One question of each group: first its answer, the one the kind
    has given least to such questions (of a person, of everyone) of
    those the group can have, then a question with that answer; of
    everyone, mostly one from the first statement's start to the last
    one's end."""
    asked, ends = [], (r.premises[0].p, r.premises[-1].q)
    for group in groups:
        by = {}
        for q in group:
            by.setdefault(answer(r, q), []).append(q)
        counted = given[group[0].who >= 0]
        value = _least(rng, by, counted)
        counted[value] += 1
        joins = [q for q in by[value] if q.who < 0 and (q.says.p, q.says.q) == ends]
        asked.append(rng.choice(joins if joins and rng.random() < ENDS else by[value]))
    return asked


def _facts(rng: random.Random, r: Record, n: int, given: Counter) -> tuple[Fact, ...]:
    """One fact about each of n people, no two the same: where it can,
    one that lets a question about them get the answer the kind has
    given people least."""
    facts, options = [], [(p, yes) for p in predicates(r) for yes in (True, False)]
    for i in range(n):
        def answers(option) -> set:
            told = Record(r.kind, r.rule, r.people, r.premises, (*facts, Fact(i, *option)))
            return {answer(told, q) for q in _of_person(told, i)}
        free = [o for o in options if o not in [(f.pred, f.yes) for f in facts]]
        want = _least(rng, (True, False, None), given)
        facts.append(Fact(i, *rng.choice([o for o in free if want in answers(o)] or free)))
    return tuple(facts)


def _draw(rng: random.Random, kind: str, given: dict[bool, Counter]) -> Record:
    """A record of a kind: its statements, its people and their facts,
    then its questions."""
    while True:
        p, q, s = rng.sample(PREDICATES, 3)
        second = Says(rng.choice(UNIVERSAL), q, s)
        premises = {"all": (Says("all", p, q),), "none": (Says("none", p, q),),
                    "chain": (Says("all", p, q), second),
                    "some": (Says("some", p, q), second)}[kind]
        n = 3 if kind == "all" else 2
        r = Record(kind, rng.random() < RULE, tuple(rng.sample(range(PEOPLE), n)), premises, ())
        r = Record(kind, r.rule, r.people, premises, _facts(rng, r, n, given[True]))
        if consistent(r):
            break
    groups = [_of_person(r, i) for i in range(n)] + ([] if kind == "all" else [_of_everyone(r)])
    asked = _pick(rng, r, groups, given)
    rng.shuffle(asked)
    return Record(kind, r.rule, r.people, premises, r.facts, tuple(asked))


def _draws() -> Iterator[Record]:
    """RECORDS of each kind, the answers of each kind, to questions of
    a person and of everyone apart, as even as its statements let them
    be."""
    for kind in KINDS:
        given = {True: Counter(), False: Counter()}
        for i in range(RECORDS):
            yield _draw(random.Random(f"logic:{kind}:{i}"), kind, given)


WORDINGS = 60          # a form is drawn below this, so it falls evenly on a predicate's 1 to 4


def _worded(r: Record, key: str) -> Record:
    """The record with a form drawn for each fact, statement and question,
    by a draw of its own, so what is said and asked stays as it was."""
    rng = random.Random(f"logic:forms:{key}")
    return replace(r, premises=tuple(replace(s, wording=rng.randrange(WORDINGS)) for s in r.premises),
                   facts=tuple(replace(f, form=rng.randrange(WORDINGS)) for f in r.facts),
                   questions=tuple(replace(q, form=rng.randrange(WORDINGS),
                                           says=q.says and replace(q.says, wording=rng.randrange(WORDINGS)))
                                   for q in r.questions))


def made() -> list[Record]:
    return list(_worded(r, str(i)) for i, r in enumerate(_draws()))


def iter_records(lang: Language) -> Iterator[tuple[Record, str]]:
    for i, r in enumerate(_draws()):
        r = _worded(r, str(i))
        yield r, render(lang, r)


def records(lang: Language) -> list[tuple[Record, str]]:
    return list(iter_records(lang))


# --- the text -------------------------------------------------------------

def name(lang: Language, i: int) -> str:
    return lang.names[i % len(lang.names)]["name"]


def _person(lang: Language, i: int) -> dict:
    """A name in the forms a predicate's own sentence takes."""
    entry = lang.names[i % len(lang.names)]
    return {"name": entry["name"], "gen": entry.get("gen", entry["name"])}


def count(lang: Language, pred: str) -> int:
    """How many forms the language says a predicate in."""
    return 1 + len(lang.logic.get("forms", {}).get(pred, []))


def words(lang: Language, pred: str, n: int = 0) -> dict:
    """A predicate's words in its form n, counted round the grammar's own
    and its `forms`: a form with `sg` has all its own words (and the
    predicate's `who`, which asks of it); one with a sentence of its own
    (`is`, `is_not`, `ask`) keeps the grammar's words besides."""
    base = lang.logic["predicates"][pred]
    k = n % count(lang, pred)
    if k == 0:
        return base
    alt = lang.logic["forms"][pred][k - 1]
    if "sg" in alt:
        return {**({"who": base["who"]} if "who" in base else {}), **alt}
    return {**base, **alt}


def own(lang: Language, f: Fact) -> str | None:
    """The sentence of its own a fact's form says it in, if it has one."""
    return words(lang, f.pred, f.form).get("is" if f.yes else "is_not")


def statement(lang: Language, s: Says) -> str:
    g = lang.logic
    return g[s.form].format(p=words(lang, s.p, s.wording), q=words(lang, s.q, s.wording))


def fact(lang: Language, r: Record, f: Fact) -> str:
    g = lang.logic
    said = own(lang, f)
    if said is not None:
        return capitalized(said.format(**_person(lang, r.people[f.who]))) + "."
    return g["is" if f.yes else "is_not"].format(name=name(lang, r.people[f.who]),
                                                p=words(lang, f.pred, f.form))


def _told(lang: Language, f: Fact) -> together.Told:
    """A fact is told with the others of its person: «Харитон читає
    щодня, але не встає рано»; one said in a sentence of its own, alone."""
    return together.Told(f, f if own(lang, f) is not None else f.who, f.pred, f.yes)


def facts_said(lang: Language, r: Record, facts) -> list[str]:
    """The facts as sentences, each with its stop: a person's facts in
    one (core/together.py)."""
    g = lang.logic

    def tail(fs: list[Fact]) -> str:
        return words(lang, fs[0].pred, fs[0].form)["sg" if fs[0].yes else "neg"]

    # a person with more facts than one is named once: none of them in a
    # sentence of its own, which would name the person again
    many = Counter(f.who for f in facts)
    facts = [replace(f, form=0) if many[f.who] > 1 and own(lang, f) is not None else f for f in facts]
    return [s + "." for s in together.sentences(
        [_told(lang, f) for f in facts], lambda fs: fact(lang, r, fs[0]).removesuffix("."), tail,
        g.get("joined"))]


def asked_of(lang: Language, pred: str, n: int, who: dict) -> str:
    """A yes-no of a person in a predicate's form n; `who` the name, or a
    pronoun, in the forms its question takes. A pronoun has no genitive
    here: a form that asks with one is asked in the grammar's own."""
    w = words(lang, pred, n)
    if "gen" not in who and "{gen}" in w["ask"]:
        w = words(lang, pred, 0)
    return w["ask"].format(**who)


def ask(lang: Language, r: Record, q: Question) -> str:
    g = lang.logic
    if q.who >= 0:
        return lang.fill(asked_of(lang, q.pred, q.form, _person(lang, r.people[q.who])))
    s = statement(lang, q.says).removesuffix(".")
    return lang.fill(g["everyone"].format(s=s[:1].lower() + s[1:]))


def said(lang: Language, value: bool | None) -> str:
    return lang.answers["unknown" if value is None else "yes" if value else "no"]


def opening(lang: Language, r: Record) -> list[str]:
    """The rule, if the record says it; then, in one line, the
    statements about everyone and the facts."""
    told = [statement(lang, s) for s in r.premises] + facts_said(lang, r, r.facts)
    return ([lang.fill(lang.logic["rule"])] if r.rule else []) + [lang.fill(" ".join(told))]


def marks(lang: Language, r: Record, text: str) -> tuple:
    """The answers «unknown» (corpus.Mark): what is said decides neither,
    where a reader who takes a rule backwards answers yes or no."""
    from nsm.core.corpus import contrast
    return tuple(contrast("logic:unknown", n) for n, q in enumerate(r.questions) if answer(r, q) is None)


def render(lang: Language, r: Record) -> str:
    out = opening(lang, r)
    for q in r.questions:
        out.append(f"> {ask(lang, r, q)}")
        out.append(f"< {said(lang, answer(r, q))}")
    return "\n".join(out)
