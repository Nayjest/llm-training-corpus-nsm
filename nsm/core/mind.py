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
a belief about a belief. The kinds:

- `moved`: two or three people, a thing, five places; the thing put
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

The grammar's `mind` section says it: `rule`, `and`, `together` (who is
there), `box`; each event by the gender of the one who acts; the
questions; `things` (nom, acc, gen as the templates take them),
`places` (`into`, `in`), `labels` and `inside` (what a box is from
under, what it holds).
"""

from __future__ import annotations

import functools
import random
from collections import Counter
from dataclasses import dataclass

from nsm.core.realize import Language

KINDS = ("moved", "contents")
RECORDS = 60              # records of each kind
PEOPLE = 50               # names a record draws from (names.yaml, by index)
THINGS = ("ball", "book", "phone", "wallet")  # no key: a false belief about one is held out (release.HELD_SCENES)
PLACES = ("drawer", "basket", "bag", "box", "cupboard")
LABELS = ("pencils", "candies", "matches", "cookies")
INSIDE = ("buttons", "stones", "coins", "shells", "nails")
EVENTS = ("put", "leave", "back", "move", "tell", "open")


@dataclass(frozen=True, slots=True)
class Event:
    kind: str             # put, leave, back, move, tell; open (contents)
    who: int              # by place in the record's people
    to: int = -1          # tell: the one told
    what: str = ""        # put, move: the place; tell: the place or what is said to be inside


@dataclass(frozen=True, slots=True)
class Question:
    kind: str             # where, look, knows, thinks (moved); real, look, knows, thinks (contents)
    a: int = -1
    b: int = -1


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
        return tuple("m" if i % 2 == 0 else "f" for i in self.people)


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
    if r.kind == "moved":
        return bool(r.events) and r.events[0].kind == "put" and all(
            e.kind != "put" for e in r.events[1:]) and not any(e.kind == "open" for e in r.events)
    return r.inside != r.thing and not any(e.kind in ("put", "move") for e in r.events)


def answer(r: Record, q: Question):
    """A place or what is inside, or True or False."""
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


def _draw(rng: random.Random, kind: str, given: dict[str, Counter], tell: str) -> Record:
    while True:
        if kind == "moved":
            n, thing, inside = rng.choice((2, 3)), rng.choice(THINGS), ""
            first = rng.choice(PLACES)
            events = [Event("put", 0, what=first)] + _events(rng, kind, n, first, first)
        else:
            n, thing, inside = rng.choice((2, 3)), rng.choice(LABELS), rng.choice(INSIDE)
            events = _events(rng, kind, n, thing, inside)
        r = Record(kind, _named(rng, n), thing, tuple(events), inside)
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
        knows = _pick(rng, {v: [p for p in range(n) if p != look[1] and (belief[p] == actual) == v]
                            for v in (True, False)}, given["knows"])
        thinks = _pick(rng, {v: [xy for xy, said in nested.items() if (said == belief[xy[1]]) == v]
                             for v in (True, False)}, given["thinks"])
        if knows and thinks:
            break
    for name, (side, _) in (("look", look), ("knows", knows), ("thinks", thinks)):
        given[name][side] += 1
    asked = (Question("where" if kind == "moved" else "real"), Question("look", look[1]),
             Question("knows", knows[1]), Question("thinks", *thinks[1]))
    return Record(kind, r.people, thing, r.events, inside, asked)


@functools.cache
def made() -> tuple[Record, ...]:
    """RECORDS of each kind, half with a telling (a sincere one or a
    lie): whether the one asked of believes what is so, knows it, and
    is right about another's belief, each as often as not."""
    out = []
    for kind in KINDS:
        given = {name: Counter() for name in ("look", "knows", "thinks")}
        out += [_draw(random.Random(f"mind:{kind}:{i}"), kind, given, ("sincere", "", "lie", "")[i % 4])
                for i in range(RECORDS)]
    return tuple(out)


def records(lang: Language) -> list[tuple[Record, str]]:
    return [(r, render(lang, r)) for r in made()]


# --- the text ---------------------------------------------------------------

def person(lang: Language, i: int) -> dict:
    """A name in its forms: `nom` and the cases names.yaml gives."""
    entry = lang.names[i % len(lang.names)]
    return {"nom": entry["name"], **{k: v for k, v in entry.items() if k not in ("name", "gender")}}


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


def event(lang: Language, r: Record, e: Event, alone: bool = True) -> str:
    """One event; a box opened before others is shown to them."""
    g = lang.mind
    key = "tell_box" if e.kind == "tell" and r.kind == "contents" else e.kind
    if e.kind == "open" and not alone:
        key = "show"
    slots = _slots(lang, r, e.who, e.to)
    if e.kind in ("put", "move"):
        slots |= {"into": g["places"][e.what]["into"], "in": g["places"][e.what]["in"]}
    if e.kind == "tell":
        said = _said(lang, e.what)
        slots |= {"said": said, "in": said.get("in", "")}
    return g[key][r.genders[e.who]].format(**slots)


def ask(lang: Language, r: Record, q: Question) -> str:
    key = q.kind if r.kind == "moved" else {"real": "real", "look": "believes",
                                            "knows": "knows_box", "thinks": "thinks_box"}[q.kind]
    return lang.fill(lang.mind[key].format(**_slots(lang, r, q.a, q.b)))


def said(lang: Language, r: Record, value) -> str:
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
    told += [event(lang, r, e, len(there) == 1) for e, there in zip(r.events, present(r))]
    return [lang.fill(g["rule"]), lang.fill(" ".join(told))]


def render(lang: Language, r: Record) -> str:
    out = opening(lang, r)
    for q in r.questions:
        out.append(f"> {ask(lang, r, q)}")
        out.append(f"< {said(lang, r, answer(r, q))}")
    return "\n".join(out)
