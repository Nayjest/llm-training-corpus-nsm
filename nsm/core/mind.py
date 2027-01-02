"""Mind records: who knows what, and what one thinks another thinks.

    Хто є в кімнаті, бачить усе, що там відбувається; хто вийшов, не бачить нічого. Кожен вірить тому, що йому кажуть, і думає, що той, хто каже, теж у це вірить.
    Оля, Тарас і Марічка в кімнаті. Оля поклала м'яч у шухляду. Тарас вийшов із кімнати. Марічка переклала м'яч у сумку. Оля вийшла з кімнати. Тарас повернувся в кімнату. Марічка сказала Тарасові, що м'яч у шафі.
    > Де зараз м'яч?
    < У сумці.
    > Де Тарас шукатиме м'яч?
    < У шафі.
    > Чи знає Оля, де м'яч?
    < Так.
    > Де, на думку Олі, Тарас шукатиме м'яч?
    < У шухляді.

The box task and past it. A record tells what happens in a room: who
is there, who leaves and comes back, who puts a thing somewhere or moves
it, who tells whom where it is (the truth, what they believe, or a lie);
or, in a box that should hold one thing, who opens it and sees another.
It asks where the thing is, where someone will look for it (what they
believe), whether they know, and where one thinks another will look:
a belief about a belief. About half the records then have one in the
room look: search for the thing (a last event, «Тарас повернувся в
кімнату й почав шукати м'яч») or open the box they have not opened yet;
and ask whether that one was surprised, or why. The kinds:

- `moved`: two or three people, a thing, eight places; the thing put
  away while all are there, then three to five events.
- `contents`: two or three people and a box from under one thing that
  holds another («коробка з-під олівців» with buttons in it); someone
  opens it while others are out (or shows it to whoever is there).

Half the records of each kind have one telling, between the only two
in the room, to one who does not know: half of them sincere (what the
teller believes, true or not), half a lie; never what the one told
believes already. Someone always ends with a false belief.

Every record first says what makes the answers exact: whoever is in the
room sees all that happens there, whoever is out sees nothing, and
everyone believes what they are told and thinks the teller believes it
too. So each one believes what the last thing they saw or were told
says; and what one thinks another believes is what the last thing both
of them saw (or one told the other) says. `minds` follows the events; a test finds the same from the
last such event.

A question of surprise applies the deeper definition of the card
`surprised` (`CARDS`): something happened that one expected otherwise.
One who searches looks where they believe the thing is; one who opens
the box expects what they believe it holds. So they were surprised
exactly where that belief, just before they looked, was not so:
«Чому Оля здивувалася, коли відкрила коробку?» — «Бо вона думала, що
там цукерки»; and not where they saw it or were told the truth: «Чи
здивувався Тарас, коли шукав м'яч?» — «Ні: він знав, що м'яч у сумці».
`expected` says it; it is asked only of one the text tells look once,
"why" only of one who was surprised, and why, yes and no as often each
(`HOW`). The record names the card, so its level is no lower than the
definition's.

The grammar's `mind` section says it: `rule`, `and`, `together` (who is
there), `box`; each event by the gender of the one who acts (the search
also as `back_search`, with the coming back just before it); the
questions, those of surprise as one string or by the gender of the one
asked of; what one `thought` or `knew` was there (`_box` for a box), by
gender, in the frames `because`, `yes_because`, `no_because`; `things`
(nom, acc, gen as the templates take them),
`places` (`into`, `in`), `labels` and `inside` (what a box is from
under, what it holds).
"""

from __future__ import annotations

import functools
import random
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace

from nsm.core.names import PEOPLE, gender, person
from nsm.core.realize import Language
from nsm.core import draws

KINDS = ("moved", "contents")
RECORDS = 240             # records of each kind
THINGS = ("ball", "book", "phone", "wallet", "map", "cup", "umbrella", "hat")  # no key: a false belief about one is held out (release.HELD_SCENES)
PLACES = ("drawer", "basket", "bag", "box", "cupboard", "backpack", "suitcase", "chest")
LABELS = ("pencils", "candies", "matches", "cookies")
INSIDE = ("buttons", "stones", "coins", "shells", "nails")
EVENTS = ("put", "leave", "back", "move", "tell", "open", "search")
# the questions of what surprised someone: why (asked only where they
# were), and whether they were
SURPRISE = ("surprised", "was_surprised")
TRIES = 200               # draws a record that asks of surprise gets to find someone who looks
HOW = ("why", "yes", "no")  # the three ways a question of surprise goes; yes as often as no
# the questions answered by applying a concept card's deeper definition
# to the record, and the card: the language must have a word for it
CARDS = {"surprised": "surprised", "was_surprised": "surprised"}


@dataclass(frozen=True, slots=True)
class Event:
    kind: str             # put, leave, back, move, tell, search (moved, last); open (contents)
    who: int              # by place in the record's people
    to: int = -1          # tell: the one told
    what: str = ""        # put, move: the place; tell: the place or what is said to be inside


@dataclass(frozen=True, slots=True)
class Question:
    kind: str             # where, look, knows, thinks (moved); real, look, knows, thinks (contents);
                          # surprised, was_surprised (both)
    a: int = -1
    b: int = -1


@dataclass(frozen=True, slots=True)
class Expected:
    """What one expected to find when they looked for the thing or
    opened the box, and whether they found otherwise: the answer to a
    question of surprise, said as why (`why`) or as yes or no."""
    why: bool
    surprised: bool
    who: int
    expected: str


@dataclass(frozen=True, slots=True)
class Record:
    kind: str
    people: tuple[int, ...]               # names, by place in the language's names
    thing: str                            # moved: the thing; contents: what the box is from under
    events: tuple[Event, ...]
    inside: str = ""                      # contents: what the box holds
    questions: tuple[Question, ...] = ()

    @property
    def genders(self) -> tuple[str, ...]:
        return tuple(map(gender, self.people))


# --- what each one sees and believes ------------------------------------------

def minds(r: Record):
    """Where the thing is (or what the box holds), what each one
    believes of it, and what each believes each other believes; None
    where the events break the rule (one out acts, one in comes back,
    a telling another hears)."""
    n = len(r.people)
    start = r.thing if r.kind == "contents" else ""
    actual = r.inside if r.kind == "contents" else ""
    present = set(range(n))
    belief = [start] * n
    nested = {(a, b): start for a in range(n) for b in range(n) if a != b}
    for e in r.events:
        if e.kind == "leave":
            if e.who not in present:
                return None
            present.discard(e.who)
        elif e.kind == "back":
            if e.who in present:
                return None
            present.add(e.who)
        elif e.kind == "search":                      # looks where they believe it is
            if e.who not in present:
                return None
        elif e.kind in ("put", "move", "open"):
            if e.who not in present:
                return None
            seen = r.inside if e.kind == "open" else e.what
            if e.kind != "open":
                actual = seen
            for p in present:
                belief[p] = seen
                for q in present - {p}:
                    nested[p, q] = seen
        else:                                         # tell: the two alone
            if present != {e.who, e.to}:
                return None
            belief[e.to] = e.what
            nested[e.who, e.to] = nested[e.to, e.who] = e.what
    return actual, belief, nested


def consistent(r: Record) -> bool:
    """The events keep the rule, the thing is put away first (moved),
    and the box holds other than it is from under (contents)."""
    if minds(r) is None:
        return False
    if any(e.kind == "search" for e in r.events[:-1]):
        return False                                  # a search ends the story
    if r.kind == "moved":
        return bool(r.events) and r.events[0].kind == "put" and all(
            e.kind != "put" for e in r.events[1:]) and not any(e.kind == "open" for e in r.events)
    return r.inside != r.thing and not any(e.kind in ("put", "move", "search") for e in r.events)


def expected(r: Record, a: int) -> tuple[bool, str] | None:
    """Whether `a` was surprised, and what they expected: the deeper
    definition of the card, something happened that one expected
    otherwise. Asked only where the text tells them look: the search
    that ends a `moved` record (one looks where one believes the thing
    is), the one time they open the box of a `contents` record. They
    expected what they believed just before, and are surprised where it
    is not so. None where the text tells no such look."""
    looks = [i for i, e in enumerate(r.events)
             if e.who == a and e.kind == ("search" if r.kind == "moved" else "open")]
    if len(looks) != 1:
        return None
    actual, belief, _ = minds(replace(r, events=r.events[:looks[0]], questions=()))
    return belief[a] != (actual if r.kind == "moved" else r.inside), belief[a]


def answer(r: Record, q: Question):
    """A place or what is inside, True or False, or what one expected
    (`Expected`)."""
    if q.kind in SURPRISE:
        surprised, belief = expected(r, q.a)
        return Expected(q.kind == "surprised", surprised, q.a, belief)
    actual, belief, nested = minds(r)
    if q.kind in ("where", "real"):
        return actual
    if q.kind == "look":
        return belief[q.a]
    if q.kind == "knows":
        return belief[q.a] == actual
    return nested[q.a, q.b]


def telling(r: Record) -> str:
    """How the record's telling goes: "" for none, "sincere" where the
    teller says what they believe, "lie" otherwise."""
    for i, e in enumerate(r.events):
        if e.kind == "tell":
            belief = minds(Record(r.kind, r.people, r.thing, r.events[:i], r.inside))[1]
            return "sincere" if belief[e.who] == e.what else "lie"
    return ""


# --- what a record tells and asks -------------------------------------------

def _pick(rng: random.Random, by: dict[bool, list], given: Counter):
    """The side of a question (yes or no, right or wrong) given least so
    far, either when even, and one of those on it; None where the record
    has none on the side owed."""
    least = min(given[True], given[False])
    sides = [side for side in (True, False) if given[side] == least and by.get(side)]
    if not sides:
        return None
    side = rng.choice(sides)
    return side, rng.choice(by[side])


def _named(rng: random.Random, n: int) -> tuple[int, ...]:
    """n names, no two the same, of any gender (a man's at an even place)."""
    return tuple(rng.sample(range(PEOPLE), n))


def _events(rng: random.Random, kind: str, n: int, start: str, actual: str) -> list[Event]:
    """Three to five events after the start that keep the rule: one in
    the room leaves, one out comes back, one in moves the thing (moved)
    or opens the box (contents), one of two alone tells the other where
    it is or what is inside: what they believe, or a lie."""
    present, out = set(range(n)), []
    belief = [start] * n
    for _ in range(rng.randint(3, 5)):
        last = out[-1] if out else None
        can = []
        if any(last != Event("back", p) for p in present) and len(present) > 1:
            can.append("leave")            # not the one who has just come back
        if any(p not in present and last != Event("leave", p) for p in range(n)):
            can.append("back")             # not the one who has just left
        if kind == "moved" or any(belief[p] != actual for p in present):
            can.append("move" if kind == "moved" else "open")   # a box opened to show someone
        told = any(e.kind == "tell" for e in out)
        if not told and len(present) == 2 and any(belief[p] != actual for p in present):
            can.append("tell")             # once, to one who does not know
        if not can:
            break
        what = "tell" if "tell" in can and rng.random() < 0.5 else rng.choice(can)
        if what == "leave":
            who = rng.choice([p for p in sorted(present) if last != Event("back", p)])
            present.discard(who)
            out.append(Event("leave", who))
        elif what == "back":
            who = rng.choice([p for p in range(n) if p not in present and last != Event("leave", p)])
            present.add(who)
            out.append(Event("back", who))
        elif what in ("move", "open"):
            who = rng.choice(sorted(present))
            if what == "move":
                actual = rng.choice([p for p in PLACES if p != actual])
            out.append(Event(what, who, what=actual if what == "move" else ""))
            for p in present:
                belief[p] = actual
        else:
            to = rng.choice([p for p in sorted(present) if belief[p] != actual])
            who = next(p for p in present if p != to)
            choices = PLACES if kind == "moved" else (start, *INSIDE)
            lies = [c for c in choices if c not in (belief[who], belief[to])]
            said = (belief[who] if belief[who] != belief[to] and rng.random() < 0.6
                    else rng.choice(lies))      # never what the one told believes already
            belief[to] = said
            out.append(Event("tell", who, to, said))
    return out


def _surprise(rng: random.Random, r: Record, given: Counter):
    """One in the room at the end looks: searches for the thing where
    they believe it is (`moved`), or opens the box, not opened by them
    before (`contents`), and not the one who did the last thing. The
    question of their surprise asks why they were, whether they were or
    whether they were not (`HOW`), one of those asked least so far, or
    why where that one cannot be asked (so yes and no stay even); one
    who has just come back is the one who searches where they can be. The record with the look, how it is asked
    and the question; None where no one is on the side owed."""
    seen = minds(r)
    if seen is None:
        return None
    actual, belief, _ = seen
    there = set(range(len(r.people)))
    for e in r.events:
        if e.kind == "leave":
            there.discard(e.who)
        elif e.kind == "back":
            there.add(e.who)
    opened = {e.who for e in r.events if e.kind == "open"}
    last = r.events[-1] if r.events else None
    if last and (r.kind == "contents" or last.kind != "back"):
        opened.add(last.who)                         # not two sentences of one in a row
    by = {p: belief[p] != actual for p in sorted(there - opened)}
    least = min(given[how] for how in HOW)
    can = [how for how in HOW if given[how] == least and (how != "no") in by.values()]
    if not can and True in by.values():
        can = ["why"]                                # yes and no stay as often each
    if not can:
        return None
    how = rng.choice(can)
    who = [p for p, surprised in by.items() if surprised == (how != "no")]
    a = last.who if last and last.kind == "back" and last.who in who else rng.choice(who)
    looks = Event("search" if r.kind == "moved" else "open", a)
    return how, replace(r, events=r.events + (looks,)), Question(
        "surprised" if how == "why" else "was_surprised", a)


def _draw(rng: random.Random, kind: str, given: dict[str, Counter], tell: str,
          surprise: bool = False) -> Record:
    tries = 0
    while True:
        tries += 1
        if kind == "moved":
            n, thing, inside = rng.choice((2, 3)), rng.choice(THINGS), ""
            first = rng.choice(PLACES)
            events = [Event("put", 0, what=first)] + _events(rng, kind, n, first, first)
        else:
            n, thing, inside = rng.choice((2, 3)), rng.choice(LABELS), rng.choice(INSIDE)
            events = _events(rng, kind, n, thing, inside)
        r = Record(kind, _named(rng, n), thing, tuple(events), inside)
        surprised = _surprise(rng, r, given["surprise"]) if surprise else None
        if surprised:
            r = surprised[1]
        elif surprise and tries < TRIES:
            continue
        if not consistent(r):
            continue
        actual, belief, nested = minds(r)
        wrong = [p for p in range(n) if belief[p] != actual]
        if not wrong or (kind == "contents" and not any(e.kind == "open" for e in r.events)):
            continue
        if telling(r) != tell:
            continue
        look = _pick(rng, {v: [p for p in range(n) if (belief[p] == actual) == v]
                           for v in (True, False)}, given["look"])
        if look is None:
            continue
        # «knows» of anyone, the one asked «look» too: «Де Тарас шукатиме
        # м'яч? — У шухляді. Чи знає Тарас, де м'яч? — Ні.», the belief and
        # the world side by side of one person
        knows = _pick(rng, {v: [p for p in range(n) if (belief[p] == actual) == v]
                            for v in (True, False)}, given["knows"])
        thinks = _pick(rng, {v: [xy for xy, said in nested.items() if (said == belief[xy[1]]) == v]
                             for v in (True, False)}, given["thinks"])
        if knows and thinks:
            break
    for name, (side, _) in (("look", look), ("knows", knows), ("thinks", thinks)):
        given[name][side] += 1
    asked = (Question("where" if kind == "moved" else "real"), Question("look", look[1]),
             Question("knows", knows[1]), Question("thinks", *thinks[1]))
    if surprised:
        given["surprise"][surprised[0]] += 1
        asked += (surprised[2],)
    return Record(kind, r.people, thing, r.events, inside, asked)


def _draws() -> Iterator[Record]:
    """RECORDS of each kind, half with a telling (a sincere one or a
    lie): whether the one asked of believes what is so, knows it, and
    is right about another's belief, each as often as not. Every other
    four (so with each telling alike, and the next where one is drawn
    with no one who looks) ask too of surprise: why one was surprised,
    whether one was, whether one was not, yes as often as no."""
    for kind in KINDS:
        given = {name: Counter() for name in ("look", "knows", "thinks", "surprise")}
        planned = 0
        for i in range(RECORDS):
            planned += i // 4 % 2 == 0    # every other four: each telling
            wanted = sum(given["surprise"].values()) < planned
            yield _draw(draws.rng(f"mind:{kind}:{i}"), kind, given,
                        ("sincere", "", "lie", "")[i % 4], wanted)


@functools.cache
def made() -> tuple[Record, ...]:
    return tuple(_draws())


def iter_records(lang: Language) -> Iterator[tuple[Record, str]]:
    for r in _draws():
        yield r, render(lang, r)


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made()]


def marks(lang: Language, r: Record, text: str) -> tuple:
    """The answers that reality gets wrong (corpus.Mark): where one will
    look, or what one thinks another believes, where the belief is not
    where the thing is (or what the box holds); and «no» to whether one
    knows. A reader who follows the thing and not the minds answers
    each of these otherwise."""
    from nsm.core.corpus import contrast
    actual, belief, nested = minds(r)
    out = []
    for n, q in enumerate(r.questions):
        value = answer(r, q)
        if q.kind in ("look", "thinks") and value != actual:
            out.append(contrast("mind:belief", n, said(lang, r, actual)))
        elif q.kind == "knows" and value is False:
            out.append(contrast("mind:knows", n, said(lang, r, True)))
    return tuple(out)


# --- the text ---------------------------------------------------------------

def _said(lang: Language, what: str) -> dict:
    """What a telling says: a place, or what is inside a box."""
    g = lang.mind
    return g["places"].get(what) or g["labels"].get(what) or g["inside"][what]


def _slots(lang: Language, r: Record, a: int = -1, b: int = -1) -> dict:
    g = lang.mind
    slots = {"thing": g["things"][r.thing] if r.kind == "moved" else {},
             "label": g["labels"][r.thing] if r.kind == "contents" else {},
             "inside": g["inside"][r.inside] if r.kind == "contents" else {}}
    if a >= 0:
        slots["a"] = person(lang, r.people[a])
    if b >= 0:
        slots["b"] = person(lang, r.people[b])
    return slots


def present(r: Record) -> list[frozenset[int]]:
    """Who is in the room at each event, before it happens."""
    now, out = set(range(len(r.people))), []
    for e in r.events:
        out.append(frozenset(now))
        if e.kind == "leave":
            now.discard(e.who)
        elif e.kind == "back":
            now.add(e.who)
    return out


def event(lang: Language, r: Record, e: Event, alone: bool = True, back: bool = False) -> str:
    """One event; a box opened before others is shown to them; a search
    by one who has just come back (`back`) says both in one sentence."""
    g = lang.mind
    key = "tell_box" if e.kind == "tell" and r.kind == "contents" else e.kind
    if e.kind == "open" and not alone:
        key = "show"
    if e.kind == "search" and back:
        key = "back_search"
    slots = _slots(lang, r, e.who, e.to)
    if e.kind in ("put", "move"):
        slots |= {"into": g["places"][e.what]["into"], "in": g["places"][e.what]["in"]}
    if e.kind == "tell":
        said = _said(lang, e.what)
        slots |= {"said": said, "in": said.get("in", "")}
    return g[key][r.genders[e.who]].format(**slots)


def ask(lang: Language, r: Record, q: Question) -> str:
    key = q.kind if r.kind == "moved" else {"real": "real", "look": "believes",
                                            "knows": "knows_box", "thinks": "thinks_box",
                                            "surprised": "surprised_box",
                                            "was_surprised": "was_surprised_box"}[q.kind]
    template = lang.mind[key]
    if isinstance(template, dict):                    # by the gender of the one asked of
        template = template[r.genders[q.a]]
    return lang.fill(template.format(**_slots(lang, r, q.a, q.b)))


def _expected(lang: Language, r: Record, value: Expected) -> str:
    """Why one was surprised, or whether: what they thought was there,
    or knew was."""
    g = lang.mind
    key = ("thought" if value.surprised else "knew") + ("_box" if r.kind == "contents" else "")
    word = _said(lang, value.expected)
    clause = g[key][r.genders[value.who]].format(
        **_slots(lang, r), said=word, **{"in": word.get("in", "")})
    frame = "because" if value.why else "yes_because" if value.surprised else "no_because"
    return lang.fill(g[frame].format(clause=clause))


def said(lang: Language, r: Record, value) -> str:
    if isinstance(value, Expected):
        return _expected(lang, r, value)
    if isinstance(value, bool):
        return lang.answers["yes" if value else "no"]
    word = _said(lang, value)
    text = word["in"] if r.kind == "moved" else word["nom"]
    return lang.fill(text[:1].upper() + text[1:] + ".")


def opening(lang: Language, r: Record) -> list[str]:
    """The rule; then who is there, the box, and what happens, in one line."""
    g = lang.mind
    names = [person(lang, i)["nom"] for i in r.people]
    listed = f"{', '.join(names[:-1])} {g['and']} {names[-1]}"
    told = [g["together"].format(list=listed)]
    if r.kind == "contents":
        told.append(g["box"].format(**_slots(lang, r)))
    for i, (e, there) in enumerate(zip(r.events, present(r))):
        if e.kind == "back" and r.events[i + 1:] == (Event("search", e.who),):
            continue                                  # said with the search
        back = i > 0 and r.events[i - 1] == Event("back", e.who)
        told.append(event(lang, r, e, len(there) == 1, e.kind == "search" and back))
    return [lang.fill(g["rule"]), lang.fill(" ".join(told))]


def render(lang: Language, r: Record) -> str:
    out = opening(lang, r)
    for q in r.questions:
        out.append(f"> {ask(lang, r, q)}")
        out.append(f"< {said(lang, r, answer(r, q))}")
    return "\n".join(out)
