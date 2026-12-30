"""Instruction records: a chat that edits a list or a short text turn by
turn, as the user asks, each answer the whole result.

    Мій список: олівець, квітка, чашка, яблуко.
    > Упорядкуй слова за абеткою.
    < Квітка, олівець, чашка, яблуко.
    > Розстав пункти у зворотному порядку.
    < Яблуко, чашка, олівець, квітка.
    > Заміни в списку слово «олівець» на «морквина».
    < Яблуко, чашка, морквина, квітка.

Four kinds (`KINDS`), `RECORDS` of each:

- `list`: a list of words (the language's own words for some two
  hundred kinds of things, `_pool`) or of numbers, then three to five
  turns, each on the result of the one before: sort it (by the alphabet
  of the language, by size either way), reverse it, remove the n-th, the
  last or a named item, add one at the start or the end, before or after
  another, replace one, keep or drop those that start with a letter, the
  even or odd numbers, those above or below a number. A turn may also
  undo the last change (and the one before), ask how many there are now,
  what the list was at the start, which item is first or last, whether
  one is there («still» only of one it held). An edit the list cannot
  take — an item it lacks, a place past its end, an undo with nothing to
  undo — is refused, and the answer says why («У списку немає числа 71.»).
- `text`: two to four sentences of a story the corpus tells (a scene of
  one of the 45 `TEXTS`, without its questions, its people called by
  their first names), then two to four edits, each answered with the
  whole text on one line: a name replaced by another of the same gender
  in every form the text says it in (`names.told` tells the same text of
  the other person), a sentence deleted, two swapped, only the first n
  kept, a sentence added at the start or the end, a name or a thing
  written in capitals, the sentences numbered; or how many sentences or
  words there are (now, once something was edited).
- `branch`: a list, then turns that each hold more than one step: a
  condition with both branches («Якщо в списку більше чотирьох пунктів,
  прибери останній; якщо ні, …»), as often true as false; two or three
  edits in a row; an edit, then only the number of items, only the first
  or the last item; a yes-no asked to be answered yes or no; an undo of
  the turn before.
- `keep`: a rule about the answers given once, before the list —
  capitals, numbered items, semicolons, the count at the end, one word —
  kept by every answer after it, edits, undos and questions alike, until
  a turn drops it or puts another in its place; a rule dropped may be
  given again. Under «one word» an edit is answered «Готово.», and which
  item is first or last, or whether one is there, with the bare word;
  without it, in a sentence. A rule of how the list is written leaves
  the other answers as they are; the count ends every answer.

A record is drawn with a seed of its own, the same in every language;
a list's edits are drawn on the list as the language has it, so after a
sort by its alphabet «the third item» is that language's third, and a
letter filter keeps what its words start with. What an edit of a text
picks (a sentence, a word, a person) is found in the told text by the
draws. The grammar's `instruct` section says it all; `nsm.validate`
reads every turn back and works out each answer again.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, replace
from functools import cache

from nsm.core import arithmetic, names, words
from nsm.core.realize import Language, capitalized

KINDS = ("list", "text", "branch", "keep")
RECORDS = {"list": 200, "text": 320, "branch": 200, "keep": 200}   # drawn
TEXTS_KEPT = 240              # texts a language keeps, the first so many it tells plainly
LENGTH = (4, 7)               # items in a list at the start
NUMBERS = (1, 99)             # the numbers a list holds
WORDED = 0.5                  # how often a list is of words, not numbers
# the things a list of words names: the cards of kinds of things («a … of one
# kind») in the areas of things one can hold, see or buy; not those that are
# no thing one lists (a crowd, a trip, a noise) or that a list should not
# name (a weapon, a word with a coarse second sense)
AREAS = ("animals", "things", "work", "matter", "home", "food", "plants", "routine",
         "geography", "physics", "money", "nature", "computers")
KIND = re.compile(r"^(?:an? |some |something |a thing |things |\{)[^,]*\bof one kind\b")
UNLISTED = ("peculiarity", "enterprise", "physician", "figure", "noise", "flash", "trip", "crowd",
            "herd", "swarm", "flock", "feast", "supper", "company", "school", "program", "ass",
            "cock", "gun", "rifle", "gunpowder", "peasant", "beast")
# list edits that change the list (`undo` takes the last of them back)
EDITS = ("sort", "sort_down", "reverse", "remove_at", "remove_last", "remove", "add_start",
         "add_end", "after", "before", "replace", "keep", "drop")
FILTERS = {"words": ("letter",), "numbers": ("even", "odd", "above", "below")}
QUERIES = ("undo", "count", "start", "first", "last", "has")
ASKS = ("first", "last", "has")           # what is asked of the list itself
MODES = ("upper", "numbered", "semicolon", "count", "one_word")
REFUSED = 0.1                 # `list`: how often an edit asks what the list cannot do
UNDONE = 0.2                  # how often a turn undoes the change before (or tries to)
ASKED = 0.3                   # how often a turn asks of the list
STILL = 0.5                   # how often a question about an item the list held says «still»
TEXT_EDITS = ("rename", "delete", "swap", "keep", "add_start", "add_end", "upper", "number",
              "sentences", "words")
# the stories a text comes from: every scenario that every language tells
# plainly in two to four sentences often enough (three scenes in eight at
# least); and the scenes a sentence added to a text comes from, which name no one
TEXTS = ("wake_child", "vegetables_in_all", "two_gifts", "traits_apart", "toys_in_all",
         "sort_by_kind", "share_half", "room", "put_on_warm", "pack_away", "on_and_under",
         "morning_told_back", "learn_skill", "learn_at_home", "high_thing_alone", "gift_more",
         "fruits_in_all", "fetch", "evening", "eat_and_drink", "compare", "all_in_the_box",
         "learn_where", "hungry_morning", "morning", "found_more", "eat_some", "share_then_eat",
         "put_and_take", "share", "plant_grows", "messenger", "whole_day", "tired_evening",
         "feed_cat", "tired_sleep", "visit_grandparent", "tidy_up_told_back", "morning_run",
         "feed_dog", "give_grandparent", "guest", "ask_by_kind", "cook_soup", "good_name")
ADDED = ("on_and_under", "traits_apart")
SCENES = 200                  # scenes of each story drawn
INSTEAD = ("swap", "delete", "add_start", "add_end", "upper")   # an edit the text takes in place of one it cannot
RENAME = 0.3                  # how often a turn of a text that names people renames one, at most once
SENTENCE = re.compile(r"(?<=[.!?]) (?=[A-ZÀ-ÖØ-ÞĀ-ſА-ЯЄІЇҐ])")
PLAIN_TEXT = re.compile(r"^[^\d«»\"“”„:;()—–]+$")   # no numbers, quotes, colons or dashes


@dataclass(frozen=True, slots=True)
class Step:
    """One edit or question: what it does, what it names, which wording."""
    op: str
    a: object = None          # an item, an index, a filter: by the op
    b: object = None          # a second item; `has`: whether it is asked with «still»
    wording: int = 0


@dataclass(frozen=True, slots=True)
class Turn:
    """A user turn: one step, or more held in one turn (`branch`)."""
    form: str                 # plain, if, steps, count_only, first_only, last_only, yes_no
    steps: tuple[Step, ...] = ()
    cond: tuple = ()          # `if`, `yes_no`: (what, value, truth)
    wording: int = 0
    mode: str | None = None   # the rule a turn sets; "" — dropped; None — as it was


@dataclass(frozen=True, slots=True)
class Record:
    kind: str
    index: int
    what: str = "words"                   # a list's items: words or numbers
    items: tuple = ()                     # the list at the start: cards of things, or numbers
    turns: tuple[Turn, ...] = ()
    opening: int = 0                      # the wording that gives the list or the text
    mode: str = ""                        # `keep`: the rule given first
    scene: tuple[str, int] = ("", 0)      # `text`: the story and which of its scenes
    draws: tuple[int, ...] = ()           # `text`: what each edit picks in the told text
    ops: tuple[str, ...] = ()             # `text`: the edits, in order
    done: tuple[str, ...] = ()            # `text`, told: the edits as the text took them
    things: frozenset = frozenset()       # what the told record names: the things of its
                                          # list, or the world ids of the scenes its text is from

    @property
    def draw(self) -> str:
        return f"instruct:{self.kind}:{self.index}"


# --- the items ----------------------------------------------------------------

@cache
def _pool(code: str) -> dict[str, str]:
    """The things a language's lists name, card by card: its word for each
    kind of thing of `AREAS`, one word of the alphabet's
    letters, written as a noun is (German with a capital), no two alike."""
    from nsm.core import meaning
    lang, cards = Language.load(code), meaning.concepts().cards
    verbs = {forms.get("inf") for forms in lang.verbs.values()}
    found = {e.id: e.word for e in meaning.entries(code)
             if e.index == 0 and e.id not in UNLISTED and cards[e.id].area in AREAS
             and cards[e.id].explication and KIND.match(cards[e.id].explication[0])
             and " " not in e.word and e.word not in verbs and words.spelled(lang, e.word)
             and e.word[1:] == e.word[1:].lower()}
    said = list(found.values())
    return {k: w for k, w in found.items() if said.count(w) == 1}


def things(lang: Language) -> tuple[str, ...]:
    return tuple(_pool(lang.code))


def word(lang: Language, item) -> str:
    """An item as a list writes it: the language's word for the thing, or the number."""
    return str(item) if isinstance(item, int) else _pool(lang.code)[item]


def named(lang: Language, what: str, item, slot: str) -> str:
    """An item as an instruction names it in `slot` (nom, obj, new,
    after, before, after_to, before_to, absent, bare): «слово «груша»»,
    «після числа 12»; `_to` — after a verb of putting («vor die 14»)."""
    return lang.instruct["list"]["item"][what][slot].format(w=word(lang, item))


def letter(lang: Language, item) -> str:
    """The letter a word starts with, as it is written: «к», German „B“."""
    return word(lang, item)[:1]


def keeps(lang: Language, filt: tuple, item) -> bool:
    """Whether a filter keeps an item: a word that starts with its letter;
    an even, odd, greater or smaller number."""
    kind, value = filt
    if kind == "letter":
        return letter(lang, item) == value
    if kind == "even":
        return item % 2 == 0
    if kind == "odd":
        return item % 2 == 1
    return item > value if kind == "above" else item < value


def can(items: list, s: Step) -> bool:
    """Whether the list can take an edit: a named item it holds, a place it has."""
    if s.op in ("remove", "replace"):
        return s.a in items
    if s.op == "remove_at":
        return s.a < len(items)
    return True


def edited(lang: Language, what: str, items: list, s: Step) -> list:
    """The list after one edit it can take."""
    out = list(items)
    if s.op == "sort":
        return sorted(out, key=lambda x: words.order(lang, word(lang, x))) if what == "words" else sorted(out)
    if s.op == "sort_down":
        return sorted(out, reverse=True)
    if s.op == "reverse":
        return out[::-1]
    if s.op == "remove_at":
        return out[:s.a] + out[s.a + 1:]
    if s.op == "remove_last":
        return out[:-1]
    if s.op == "remove":
        return [x for x in out if x != s.a]
    if s.op == "add_start":
        return [s.a] + out
    if s.op == "add_end":
        return out + [s.a]
    if s.op in ("after", "before"):
        at = out.index(s.b) + (s.op == "after")
        return out[:at] + [s.a] + out[at:]
    if s.op == "replace":
        return [s.b if x == s.a else x for x in out]
    if s.op in ("keep", "drop"):
        return [x for x in out if keeps(lang, s.a, x) == (s.op == "keep")]
    raise ValueError(s.op)


def holds(lang: Language, items: list, cond: tuple) -> bool:
    what, value, _ = cond
    if what == "has":
        return value in items
    if what == "more":
        return len(items) > value
    return items[0] > items[-1]           # first_more


# --- drawing a list's steps ---------------------------------------------------

def _fresh(lang: Language, rng: random.Random, what: str, items: list, used: set) -> object:
    """An item not in the list nor used before in the record."""
    pool = things(lang) if what == "words" else range(NUMBERS[0], NUMBERS[1] + 1)
    return rng.choice([x for x in pool if x not in items and x not in used])


def _filters(lang: Language, what: str, items: list, op: str) -> list[tuple]:
    """The filters that take some items away and leave two at least."""
    if what == "words":
        specs = [("letter", c) for c in sorted({letter(lang, x) for x in items})]
    else:
        specs = [("even", None), ("odd", None)] + [(k, x) for x in sorted(items) for k in ("above", "below")]
    return [f for f in specs if 2 <= len(edited(lang, what, items, Step(op, f))) < len(items)]


def _edit(lang: Language, rng: random.Random, what: str, items: list, used: set,
          allow=EDITS, after: str = "") -> Step:
    """One edit that changes the list and leaves at least two items, not
    the same edit as the one `after`."""
    ops = [op for op in allow
           if op != after and not (what == "words" and op == "sort_down")
           and not (op in ("remove_at", "remove_last", "remove", "keep", "drop") and len(items) <= 2)
           and not (op == "sort" and what == "numbers" and items == sorted(items))
           and not (op == "sort_down" and items == sorted(items, reverse=True))
           and not (op == "sort" and what == "words" and items == edited(lang, what, items, Step(op)))
           and not (op in ("keep", "drop") and not _filters(lang, what, items, op))]
    op = rng.choice(ops)
    w = rng.randrange(12)
    if op == "remove_at":
        return Step(op, rng.randrange(len(items)), wording=w)
    if op == "remove":
        return Step(op, rng.choice(items), wording=w)
    if op in ("add_start", "add_end", "after", "before", "replace"):
        new = _fresh(lang, rng, what, items, used)
        used.add(new)
        if op in ("add_start", "add_end"):
            return Step(op, new, wording=w)
        if op == "replace":
            return Step(op, rng.choice(items), new, wording=w)
        return Step(op, new, rng.choice(items), wording=w)
    if op in ("keep", "drop"):
        specs = _filters(lang, what, items, op)
        kind = rng.choice(sorted({f[0] for f in specs}))
        return Step(op, rng.choice([f for f in specs if f[0] == kind]), wording=w)
    return Step(op, wording=w)


def _refused(lang: Language, rng: random.Random, what: str, items: list, used: set, nth: int) -> Step:
    """An edit the list cannot take: an item it lacks removed or replaced,
    a place past its end."""
    w = rng.randrange(12)
    kinds = ["remove", "replace"] + (["remove_at"] if len(items) < nth else [])
    op = rng.choice(kinds)
    absent = _fresh(lang, rng, what, items, set())
    if op == "remove_at":
        return Step(op, rng.randrange(len(items), nth), wording=w)
    if op == "replace":
        new = _fresh(lang, rng, what, items + [absent], used)
        used.add(new)
        return Step(op, absent, new, wording=w)
    return Step(op, absent, wording=w)


def _asking(lang: Language, rng: random.Random, what: str, history: list, used: set,
            ops=ASKS) -> Step:
    """A question about the list as it is: its first or last item, or
    whether it holds one — one it holds, one it held («still»), or a new one."""
    op = rng.choice(ops)
    w = rng.randrange(12)
    if op != "has":
        return Step(op, wording=w)
    current = history[-1]
    gone = sorted({x for h in history for x in h} - set(current), key=str)
    if rng.random() < 0.5:
        return Step(op, rng.choice(current), rng.random() < STILL, w)
    if gone and rng.random() < 0.5:
        return Step(op, rng.choice(gone), rng.random() < STILL, w)
    return Step(op, _fresh(lang, rng, what, current, used), False, w)


def _start(lang: Language, rng: random.Random, what: str = "") -> tuple[str, list]:
    what = what or ("words" if rng.random() < WORDED else "numbers")
    n = rng.randint(*LENGTH)
    pool = list(things(lang)) if what == "words" else list(range(NUMBERS[0], NUMBERS[1] + 1))
    return what, rng.sample(pool, n)


def _next(lang: Language, rng: random.Random, what: str, history: list, used: set,
          last: str, mode: str = "", refuse: bool = False) -> Step:
    """One turn's step: an undo (or one with nothing to undo, where `refuse`),
    a question, an edit the list cannot take (where `refuse`), or an edit."""
    roll = rng.random()
    nth = len(lang.instruct["list"]["nth"])
    if roll < UNDONE and (len(history) > 1 or (refuse and last)):
        return Step("undo", wording=rng.randrange(12))
    roll = rng.random()
    if last and roll < ASKED:
        ops = [op for op in ("count", "start", *ASKS)
               if op != last and not (op == "count" and mode == "count")
               and not (op == "start" and mode == "one_word")]
        op = rng.choice(ops)
        if op in ASKS:
            return _asking(lang, rng, what, history, used, (op,))
        return Step(op, wording=rng.randrange(12))
    if refuse and roll > 1 - REFUSED:
        return _refused(lang, rng, what, history[-1], used, nth)
    return _edit(lang, rng, what, history[-1], used, after=last)


def _did(lang: Language, what: str, history: list, s: Step) -> None:
    """The lists so far after a step: an edit added, an undo taking one back."""
    if s.op == "undo":
        if len(history) > 1:
            history.pop()
    elif s.op in EDITS and can(history[-1], s):
        history.append(edited(lang, what, history[-1], s))


def _list_record(i: int, lang: Language) -> Record:
    rng = random.Random(f"instruct:list:{i}")
    what, items = _start(lang, rng)
    used = set(items)
    turns: list[Turn] = []
    history = [list(items)]
    for _ in range(rng.randint(3, 5)):
        last = turns[-1].steps[0].op if turns else ""
        s = _next(lang, rng, what, history, used, last, refuse=True)
        turns.append(Turn("plain", (s,)))
        _did(lang, what, history, s)
    return Record("list", i, what, tuple(items), tuple(turns), rng.randrange(12))


# --- branch ---------------------------------------------------------------------

# the edits a turn of more than one step is made of
SAFE = ("remove_last", "remove_at", "add_start", "add_end", "reverse", "sort", "replace", "remove")
SIZED = ("remove_last", "remove_at", "remove", "add_start", "add_end", "after", "before")
FORMS = ("if", "steps", "count_only", "first_only", "last_only", "yes_no", "undo")


def _branch_record(i: int, lang: Language) -> Record:
    rng = random.Random(f"instruct:branch:{i}")
    what, items = _start(lang, rng)
    used = set(items)
    history = [list(items)]
    turns: list[Turn] = []
    for t in range(rng.randint(2, 4)):
        shown = history[-1]
        form = ("if", "steps")[i % 2] if t == 0 else rng.choice(
            [f for f in FORMS if f != "undo" or (len(history) > 1 and turns[-1].form != "yes_no")])
        w = rng.randrange(12)
        if form == "undo":
            s = Step("undo", wording=w)
            turns.append(Turn("plain", (s,)))
            _did(lang, what, history, s)
        elif form == "if":
            truth = rng.random() < 0.5
            kind = rng.choice(["has", "more"] + (["first_more"] if what == "numbers" else []))
            if kind == "has":
                value = rng.choice(shown) if truth else _fresh(lang, rng, what, shown, used)
            elif kind == "more":
                value = len(shown) - 1 if truth else len(shown) + rng.choice((0, 1))
                value = min(max(value, 3), 6)
                truth = len(shown) > value
            else:
                value, truth = None, shown[0] > shown[-1]
            a = _edit(lang, rng, what, shown, used, SAFE)
            b = _edit(lang, rng, what, shown, used, [op for op in SAFE if op != a.op])
            turns.append(Turn("if", (a, b), (kind, value, truth), w))
            history.append(edited(lang, what, shown, a if truth else b))
        elif form == "steps":
            steps: list[Step] = []
            before = [shown]
            for _ in range(rng.choice((2, 3))):
                allow = [op for op in SAFE if op not in {x.op for x in steps}]
                for _ in range(20):          # not a step that takes back the one before
                    s = _edit(lang, rng, what, shown, used, allow)
                    if edited(lang, what, shown, s) not in before[-2:]:
                        break
                steps.append(s)
                shown = edited(lang, what, shown, s)
                before.append(shown)
            turns.append(Turn("steps", tuple(steps), wording=w))
            history.append(shown)
        elif form == "yes_no":
            s = _asking(lang, rng, what, history, used, ("has",))
            turns.append(Turn("yes_no", (s,), ("has", s.a, s.a in shown), w))
        else:
            s = _edit(lang, rng, what, shown, used, SIZED if form == "count_only" else SAFE)
            turns.append(Turn(form, (s,), wording=w))
            history.append(edited(lang, what, shown, s))
    return Record("branch", i, what, tuple(items), tuple(turns), rng.randrange(12))


# --- keep -----------------------------------------------------------------------

def _keep_record(i: int, lang: Language) -> Record:
    """A rule, then four or five turns of edits, undos and questions about
    the list, each answered as the rule says; one of the later turns drops
    the rule or puts another in its place, and a rule dropped may be given
    again. Under «one word» edits and questions take turns."""
    rng = random.Random(f"instruct:keep:{i}")
    mode = MODES[i % len(MODES)]
    what, items = _start(lang, rng, "words" if mode == "upper" else "")
    used = set(items)
    history = [list(items)]
    turns: list[Turn] = []
    n = rng.randint(4, 5)
    at = rng.randint(2, n - 2)              # the turn that drops or changes the rule
    rule = mode
    for t in range(n):
        change = None
        if t == at:
            others = [m for m in MODES if m != rule and not (m == "upper" and what == "numbers")]
            change = rng.choice(others) if rng.random() < 0.5 else ""
        elif t > at and not rule and rng.random() < 0.5:
            change = rng.choice([m for m in MODES if not (m == "upper" and what == "numbers")])
        then = rule if change is None else change
        last = turns[-1].steps[0].op if turns else ""
        if then == "one_word" and last in EDITS:
            s = _asking(lang, rng, what, history, used, (*ASKS, "count"))
            if s.op == "count":
                s = Step("count", wording=s.wording)
        else:
            s = _next(lang, rng, what, history, used, last if t else "", then)
        turns.append(Turn("plain", (s,), wording=rng.randrange(12), mode=change))
        _did(lang, what, history, s)
        rule = then
    return Record("keep", i, what, tuple(items), tuple(turns), rng.randrange(12), mode)


# --- text -----------------------------------------------------------------------

def _text_record(i: int, lang: Language) -> Record:
    """Two to four turns, at least two of them edits: at most one count,
    and the numbering last, as nothing is edited after it."""
    rng = random.Random(f"instruct:text:{i}")
    scene = (TEXTS[i % len(TEXTS)], rng.randrange(SCENES))
    n = rng.randint(2, 4)
    counts = rng.randrange(n + 1) if n > 2 else n      # the turn that counts, if any
    ops: list[str] = []
    for t in range(n):
        if t == counts:
            ops.append(rng.choice(("sentences", "words")))
            continue
        adds = ("add_start", "add_end")
        edits = [op for op in TEXT_EDITS[:8] if (op != "number" or t == n - 1) and op not in ops[-1:]
                 and not (op in adds and ops[-1:] and ops[-1] in adds)
                 and not (op == "rename" and not _peopled(scene[0]))]
        named = _peopled(scene[0]) and "rename" not in ops and rng.random() < RENAME
        ops.append("rename" if named else rng.choice(edits))
    return Record("text", i, opening=rng.randrange(12), scene=scene,
                  draws=tuple(rng.randrange(10 ** 6) for _ in range(2 * n)), ops=tuple(ops))


@cache
def _peopled(name: str) -> bool:
    """Whether a story's scenes name people: a text of it may rename one."""
    m = names.marked(Language.load("en"))
    return any(names.slots(_marked_text(m, name, k) or "") for k in range(3))


@cache
def _library():
    from nsm.core.story import Library
    return Library.load()


@cache
def _scene(name: str, index: int):
    from nsm.core.story import generate, seeded
    return generate(_library(), seeded("instruct:text", name, index), name)


def told_scene(lang: Language, name: str, index: int, people: dict[int, dict] | None = None
               ) -> tuple[str, dict[int, dict]] | None:
    """A scene told without its questions, its people by their first
    names alone (from the train names, of each slot's gender); `people`
    gives some slots a name of the caller's. None where the language
    does not tell it plainly."""
    m = names.marked(lang)
    text = _marked_text(m, name, index)
    if text is None:
        return None
    rng = random.Random(f"instruct:names:{name}:{index}")
    train = names.pools(lang)[0]
    chosen: dict[int, dict] = dict(people or {})
    taken = {f for e in chosen.values() for f in names._forms_of(e)}
    for slot in names.slots(text):
        if slot not in chosen:
            g = lang.names[slot]["gender"]
            chosen[slot] = names.draw(train.first[g], rng, taken)
    called = {slot: names.Called(*[names.declined(lang, "{first}", {"first": e})] * 2)
              for slot, e in chosen.items()}
    said = names.told(m, text, called) if names.slots(text) else text
    if "\n" in said or not PLAIN_TEXT.match(said):
        return None
    return said, chosen


_TOLD: dict[tuple[str, str, int], str | None] = {}


def _marked_text(m: Language, name: str, index: int) -> str | None:
    """A scene told by the marked language, once per language."""
    key = (m.code, name, index)
    if key not in _TOLD:
        library = _library()
        _TOLD[key] = (m.render(_scene(name, index), with_questions=False,
                               rng=random.Random(f"instruct:{name}:{index}"))
                      if m.supports(library.scenarios[name], library.actions) else None)
    return _TOLD[key]


def sentences_of(text: str) -> list[str]:
    return SENTENCE.split(text)


@cache
def _added(code: str) -> dict[str, tuple[str, int]]:
    """Sentences to add to a text, those of scenes that name no one, each
    with the scene it is from."""
    lang = Language.load(code)
    out: dict[str, tuple[str, int]] = {}
    for name in ADDED:
        for k in range(SCENES):
            told = told_scene(lang, name, k)
            if told:
                for s in sentences_of(told[0]):
                    out.setdefault(s, (name, k))
    return out


def added(code: str) -> tuple[str, ...]:
    return tuple(_added(code))


@dataclass(frozen=True, slots=True)
class Edit:
    """A text edit as a language does it, found in the told text."""
    op: str
    a: object = None
    b: object = None
    wording: int = 0


def text_edits(lang: Language, r: Record) -> tuple[str, list[Edit], list[str]] | None:
    """The told text, each edit as it picks in it, and each result: the
    text after an edit, or a count. An edit the text cannot take where it
    comes (a name it no longer says, one sentence left to delete) adds a
    sentence at the end instead. None where the language does not tell
    the scene plainly in two to four sentences."""
    told = told_scene(lang, *r.scene)
    if told is None:
        return None
    text, people = told
    sents = sentences_of(text)
    if not 2 <= len(sents) <= 4:
        return None
    current = list(sents)
    edits: list[Edit] = []
    results: list[str] = []
    d = iter(r.draws)
    for op in r.ops:
        x, y = next(d), next(d)
        w = x % 12
        edit, again = _text_edit(lang, r, op, x, y, current, people, edits)
        k = 0
        while edit is None and k < len(INSTEAD):     # another edit the text can take
            other = INSTEAD[(y + k) % len(INSTEAD)]
            if other not in r.ops[-1:]:
                edit, again = _text_edit(lang, r, other, x, y, current, people, edits)
            k += 1
        if edit is None:
            return None
        edit = Edit(edit.op, edit.a, edit.b, w)
        if again is not None:                       # a rename: the text told of the new name
            current, people = again
        else:
            current = _edited_text(current, edit)
        edits.append(edit)
        if edit.op == "number":
            results.append(" ".join(f"{k}. {s}" for k, s in enumerate(current, 1)))
        elif edit.op in ("sentences", "words"):
            results.append(_count(lang, _counted(edit.op, current)))
        else:
            results.append(" ".join(current))
    return text, edits, results


def _addable(lang: Language, current: list[str], y: int) -> str:
    pool = [s for s in added(lang.code) if s not in current]
    return pool[y % len(pool)]


def _said(form: str, text: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(form)}(?!\w)", text) is not None


def _text_edit(lang: Language, r: Record, op: str, x: int, y: int, current: list[str],
               people: dict, edits: list[Edit]) -> tuple[Edit | None, tuple | None]:
    """One edit as it picks in the text so far, and for a rename the
    text told of the new name with the edits before done again; None
    where the text cannot take it."""
    joined = " ".join(current)
    if op == "rename":
        present = [slot for slot in sorted(people)
                   if any(f in joined and _said(f, joined) for f in names._forms_of(people[slot]))]
        if not present:
            return None, None
        slot = present[x % len(present)]
        old, g = people[slot], lang.names[slot]["gender"]
        taken = {f for e in people.values() for f in names._forms_of(e)}
        both = _unisex(lang)
        if old["name"] in both:
            return None, None
        first = names.pools(lang)[0].first[g]
        # the first name from the draw on that the text says nowhere, and
        # whose text is this one with its forms put in, up to the euphony
        # next to them («в Івана», «у Петра»); not French «d'Estelle»,
        # «de Hermione»
        tries = 0
        for k in range(len(first)):
            new = first[(y + k) % len(first)]
            if (new["name"] in both or names._forms_of(new) & taken
                    or any(f in joined and _said(f, joined) for f in names._forms_of(new))
                    or not _maps(lang, old, new)):
                continue
            tries += 1
            if tries > 8:
                break
            renamed = {**people, slot: new}
            retold = told_scene(lang, *r.scene, people=renamed)
            if retold is None:
                break
            again = sentences_of(retold[0])
            for e in edits:                         # the edits before, on the text told of the new name
                again = _edited_text(again, e)
            if len(again) == len(current) and _swapped(lang, old, new, joined) == _plain(lang, " ".join(again)):
                return Edit(op, old["name"], new["name"]), (again, renamed)
        return None, None
    if op in ("delete", "swap", "keep", "number") and len(current) < 2:
        return None, None
    if op == "delete":
        return Edit(op, y % len(current)), None
    if op == "swap":
        pairs = [(a, b) for a in range(len(current)) for b in range(a + 1, len(current))
                 if not (edits and edits[-1].op == "swap" and (edits[-1].a, edits[-1].b) == (a, b))]
        return (Edit(op, *pairs[y % len(pairs)]), None) if pairs else (None, None)
    if op == "keep":
        return Edit(op, 1 + y % (min(len(current), 4) - 1)), None
    if op in ("add_start", "add_end"):
        if len(current) >= 5:
            return None, None
        return Edit(op, _addable(lang, current, y)), None
    if op == "upper":
        # a word that names something: a thing of the world in any of its
        # forms, or a person; said once, at a sentence's start or not
        content = _content(lang.code) | {f for e in people.values() for f in names._forms_of(e)}
        tokens = [t.strip(".,!?") for t in joined.split()]
        plain = [t if t in content else t[:1].lower() + t[1:] for t in tokens]
        once = sorted({t for t in plain if t in content and len(t) >= 3 and t.isalpha()
                       and plain.count(t) == 1 and t.upper() != t})
        return (Edit(op, once[y % len(once)]), None) if once else (None, None)
    if op in ("sentences", "words") and not _countable(_counted(op, current)):
        other = "words" if op == "sentences" else "sentences"
        return (Edit(other), None) if _countable(_counted(other, current)) else (None, None)
    return Edit(op), None                           # number, sentences, words


def _counted(op: str, sents: list[str]) -> int:
    """Sentences, or words: what is written apart and has a letter or a digit."""
    if op == "sentences":
        return len(sents)
    return sum(any(c.isalnum() for c in t) for t in " ".join(sents).split())


def _countable(n: int) -> bool:
    """A count said alone the same whatever it counts: not one, twenty-one,
    … (one sentence, «одне речення»; «una frase»)."""
    return not (n % 10 == 1 and n % 100 != 11)


@cache
def _unisex_of(code: str) -> frozenset[str]:
    lang = Language.load(code)
    m = {e["name"] for e in lang.first_names.get("m", ())}
    return frozenset(e["name"] for e in lang.first_names.get("f", ()) if e["name"] in m)


def _unisex(lang: Language) -> frozenset[str]:
    """First names of both genders («Camille»): a text renamed to one could
    be of either."""
    return _unisex_of(lang.code)


def _swapped(lang: Language, old: dict, new: dict, text: str) -> str:
    """The text with each form of the old name the same form of the new, as plain."""
    a = names.declined(lang, "{first}", {"first": old})
    b = names.declined(lang, "{first}", {"first": new})
    forms = {a[case]: b[case] for case in a}
    pattern = "(?<!\\w)(" + "|".join(map(re.escape, sorted(forms, key=len, reverse=True))) + ")(?!\\w)"
    return _plain(lang, re.sub(pattern, lambda m: forms[m.group(1)], text))


def _plain(lang: Language, text: str) -> str:
    """A text with each word the euphony varies («у», «в») one way."""
    variants = lang.naming.get("variants", {})
    if not variants:
        return text
    pattern = "(?<!\\w)(" + "|".join(map(re.escape, variants)) + ")(?!\\w)"
    return re.sub(pattern, lambda m: variants[m.group(1)], text)


def _maps(lang: Language, old: dict, new: dict) -> bool:
    """Whether each form of the old name stands for one form of the new:
    a form two cases share (gen and obj, «Івана») shared by the new name too."""
    a = names.declined(lang, "{first}", {"first": old})
    b = names.declined(lang, "{first}", {"first": new})
    pairs: dict[str, str] = {}
    for case in a:
        if pairs.setdefault(a[case], b[case]) != b[case]:
            return False
    return True


def _edited_text(sents: list[str], e: Edit) -> list[str]:
    out = list(sents)
    if e.op == "delete":
        return out[:e.a] + out[e.a + 1:]
    if e.op == "swap":
        out[e.a], out[e.b] = out[e.b], out[e.a]
        return out
    if e.op == "keep":
        return out[:e.a]
    if e.op == "add_start":
        return [e.a] + out
    if e.op == "add_end":
        return out + [e.a]
    if e.op == "upper":
        either = "|".join(map(re.escape, dict.fromkeys((e.a, capitalized(e.a)))))
        return [re.sub(rf"(?<!\w)(?:{either})(?!\w)", e.a.upper(), s) for s in out]
    return out


@cache
def _content(code: str) -> frozenset[str]:
    """Every one-word form of the world's things in a language."""
    lang = Language.load(code)
    return frozenset(v for w in lang.objects.values() for k, v in w.items()
                     if isinstance(v, str) and k not in ("object", "gender") and v.isalpha())


def _count(lang: Language, n: int) -> str:
    return capitalized(arithmetic.number(lang, n)) + "."


def _items(lang: Language, n: int) -> str:
    """How many items a list has, said alone; `counts` — where the word
    for items asks another form («Dwie.» of «pozycje»)."""
    return lang.instruct["list"].get("counts", {}).get(str(n)) or _count(lang, n)


# --- the record's text ------------------------------------------------------------

def variant(options, n: int) -> str:
    return options[n % len(options)] if isinstance(options, list) else options


def said_list(lang: Language, items: list, what: str, mode: str = "") -> str:
    """A list as an answer says it, by the rule in force."""
    shown = [word(lang, x) for x in items]
    g = lang.instruct["keep"]
    if mode == "upper":
        return ", ".join(w.upper() for w in shown) + "."
    if mode == "numbered":
        return ", ".join(f"{k}) {w}" for k, w in enumerate(shown, 1)) + "."
    if mode == "semicolon":
        return capitalized(g["semicolon"].join(shown)) + "."
    return capitalized(", ".join(shown)) + "."


def clause(lang: Language, what: str, s: Step) -> str:
    """An edit as a clause, small first letter and no stop."""
    ops = lang.instruct["list"]["ops"]
    g = lang.instruct["list"]
    if s.op in ("sort", "sort_down"):
        return variant(ops[s.op][what], s.wording)
    if s.op in ("keep", "drop"):
        kind, value = s.a
        return variant(ops[s.op][kind], s.wording).format(letter=value, n=value)
    slots = {}
    if s.op == "remove_at":
        slots["nth"] = g["nth"][s.a]
    if s.op in ("remove", "add_start", "add_end", "after", "before", "replace"):
        slots["obj"] = named(lang, what, s.a, "obj")
    if s.op in ("after", "before"):
        slots[s.op] = named(lang, what, s.b, s.op)
        slots[s.op + "_to"] = named(lang, what, s.b, s.op + "_to")
    if s.op == "replace":
        slots["new"] = named(lang, what, s.b, "new")
    return variant(ops[s.op], s.wording).format(**slots)


def sentence(text: str) -> str:
    return capitalized(text) + "."


def _cond(lang: Language, what: str, t: Turn) -> str:
    g = lang.instruct["branch"]["if"]
    kind, value, _ = t.cond
    a, b = (clause(lang, what, s) for s in t.steps)
    if kind == "has":
        tmpl = variant(g["has"], t.wording).replace("{nom}", named(lang, what, value, "nom"))
    elif kind == "more":
        tmpl = variant(g["more"][str(value)], t.wording)
    else:
        tmpl = variant(g["first_more"], t.wording)
    return sentence(tmpl.format(a=a, b=b))


def refusal(lang: Language, what: str, items: list, s: Step) -> str:
    """Why the list cannot take an edit: no such item, no such place."""
    g = lang.instruct["list"]["refuse"]
    if s.op == "remove_at":
        return g["past"].format(n=len(items))
    return g["absent"].format(absent=named(lang, what, s.a, "absent"))


def _step(lang: Language, what: str, s: Step, history: list, mode: str) -> tuple[str, str]:
    """A plain turn's step asked, and its answer by the rule in force; the
    lists so far changed as it says."""
    g = lang.instruct
    current = history[-1]
    if s.op == "undo":
        ask = variant(g["list"]["undo"], s.wording)
        if len(history) < 2:
            return ask, g["list"]["refuse"]["nothing"]
        history.pop()
    elif s.op == "count":
        return variant(g["list"]["count"], s.wording), _items(lang, len(current))
    elif s.op == "start":
        return variant(g["list"]["start"], s.wording), said_list(lang, history[0], what, mode)
    elif s.op in ASKS:
        wordings = g["keep"]["ask"]["has_still" if s.op == "has" and s.b else s.op]
        ask = variant(wordings, s.wording).format(nom=named(lang, what, s.a, "nom") if s.a is not None else "")
        return ask, _asked(lang, what, current, s, mode == "one_word")
    else:
        ask = sentence(clause(lang, what, s))
        if not can(current, s):
            return ask, refusal(lang, what, current, s)
        history.append(edited(lang, what, current, s))
    if mode == "one_word":
        return ask, variant(g["keep"]["done"], s.wording)
    return ask, said_list(lang, history[-1], what, mode)


def list_lines(lang: Language, r: Record) -> list[str]:
    g = lang.instruct
    items = list(r.items)
    history = [items]
    mode = r.mode
    out = []
    if r.kind == "keep":
        out.append(variant(g["keep"]["set"][mode], r.opening))
    out.append(variant(g["list"]["open"][r.what], r.opening).format(
        list=", ".join(word(lang, x) for x in items)))
    for t in r.turns:
        current = history[-1]
        if t.form == "plain":
            ask, answer = _step(lang, r.what, t.steps[0], history, mode if t.mode is None else t.mode)
            if t.mode is not None:
                ask = _rule(lang, t, ask, bool(mode))
                mode = t.mode
            if mode == "count":
                answer = f"{answer} {g['keep']['total'].format(n=len(history[-1]))}"
        elif t.form == "if":
            a, b = t.steps
            ask = _cond(lang, r.what, t)
            history.append(edited(lang, r.what, current, a if holds(lang, current, t.cond) else b))
            answer = said_list(lang, history[-1], r.what)
        elif t.form == "steps":
            done, said = list(current), []
            for s in t.steps:
                said.append(clause(lang, r.what, s))
                done = edited(lang, r.what, done, s)
            st = g["branch"]["steps"]["two" if len(said) == 2 else "three"]
            ask = sentence(variant(st, t.wording).format(**dict(zip("abc", said))))
            history.append(done)
            answer = said_list(lang, done, r.what)
        elif t.form == "yes_no":
            s = t.steps[0]
            ask = variant(g["branch"]["yes_no_still" if s.b else "yes_no"], t.wording).format(
                nom=named(lang, r.what, s.a, "nom"))
            answer = lang.answers["yes" if s.a in current else "no"]
        else:                                   # count_only, first_only, last_only
            s = t.steps[0]
            done = edited(lang, r.what, current, s)
            history.append(done)
            ask = capitalized(variant(g["branch"][t.form], t.wording).format(op=clause(lang, r.what, s)))
            if t.form == "count_only":
                answer = f"{len(done)}."
            else:
                answer = capitalized(word(lang, done[0] if t.form == "first_only" else done[-1])) + "."
        out += [f"> {ask}", f"< {answer}"]
    return out


def _rule(lang: Language, t: Turn, ask: str, in_force: bool) -> str:
    """A turn that drops the rule in force, puts another in its place, or
    gives one again, before what it asks."""
    g = lang.instruct["keep"]
    said = [variant(g["cancel"], t.wording)] if in_force else []
    if t.mode:
        said.append(variant(g["set"][t.mode], t.wording // 2))
    return " ".join([*said, ask])


def _asked(lang: Language, what: str, items: list, s: Step, short: bool) -> str:
    g = lang.instruct["keep"]
    if s.op == "has":
        yes = s.a in items
        return lang.answers["yes" if yes else "no"] if short else g["has"]["yes" if yes else "no"]
    item = items[0] if s.op == "first" else items[-1]
    if short:
        return capitalized(word(lang, item)) + "."
    return g[s.op].format(bare=named(lang, what, item, "bare"))


def text_lines(lang: Language, r: Record) -> list[str] | None:
    done = text_edits(lang, r)
    if done is None:
        return None
    text, edits, results = done
    g = lang.instruct["text"]
    out = [variant(g["open"], r.opening).format(text=text)]
    edited_yet = False
    for e, result in zip(edits, results):
        tmpl = g[e.op] if edited_yet or e.op not in ("sentences", "words") else g[e.op + "_start"]
        edited_yet |= e.op not in ("sentences", "words")
        if e.op == "keep":
            ask = variant(tmpl[e.a - 1], e.wording)
        else:
            ask = variant(tmpl, e.wording)
        slots = {}
        if e.op == "rename":
            slots = {"a": e.a, "b": e.b}
        elif e.op == "delete":
            slots = {"nth": g["nth"][e.a]}
        elif e.op == "swap":
            slots = {"a": g["nth"][e.a], "b": g["nth"][e.b]}
        elif e.op in ("add_start", "add_end"):
            slots = {"s": e.a}
        elif e.op == "upper":
            slots = {"w": e.a}
        out += [f"> {ask.format(**slots)}", f"< {result}"]
    return out


# --- the records ------------------------------------------------------------------

DRAWS = {"list": _list_record, "branch": _branch_record, "keep": _keep_record, "text": _text_record}


def made(lang: Language | None = None) -> tuple[Record, ...]:
    """Every record of a language (Ukrainian by default). A list's edits
    are drawn on the list as the language has it: after a sort by its
    alphabet, «the third item» is that language's third."""
    lang = lang or Language.load("uk")
    if lang.code not in _MADE:
        _MADE[lang.code] = tuple(DRAWS[kind](i, lang) for kind in KINDS for i in range(RECORDS[kind]))
    return _MADE[lang.code]


_MADE: dict[str, tuple[Record, ...]] = {}


def render(lang: Language, r: Record) -> str | None:
    lines = text_lines(lang, r) if r.kind == "text" else list_lines(lang, r)
    return "\n".join(lines) if lines else None


def _refuses(lang: Language, r: Record) -> bool:
    """Whether a turn of a list asks what the list cannot do."""
    history = [list(r.items)]
    for t in r.turns:
        if t.form != "plain":
            return False                    # `branch` refuses nothing
        s = t.steps[0]
        if (s.op == "undo" and len(history) < 2) or (s.op in EDITS and not can(history[-1], s)):
            return True
        _did(lang, r.what, history, s)
    return False


def named_things(lang: Language, r: Record) -> frozenset:
    """What a record names besides its instructions, for its layer: the
    things of its list, the ones its edits add or ask of; or the world
    ids of the scene its text tells and of the scenes it adds sentences of."""
    if r.kind != "text":
        found = set(r.items) | ({"instruct:refuse"} if _refuses(lang, r) else set())
        for t in r.turns:
            found |= {x for s in t.steps for x in (s.a, s.b) if isinstance(x, str) and x in _pool(lang.code)}
            found |= {x for x in t.cond[1:2] if isinstance(x, str)}
        return frozenset(x for x in found if r.what == "words" or x == "instruct:refuse")
    from nsm.concepts import world_ids
    scenes = {r.scene}
    done = text_edits(lang, r)
    if done:
        scenes |= {_added(lang.code)[e.a] for e in done[1] if e.op in ("add_start", "add_end")}
    return frozenset(i for name, k in scenes for i in world_ids(_scene(name, k)))


def records(lang: Language) -> list[tuple[Record, str]]:
    """Each record and its text, once; none where the grammar has no
    `instruct` section, and no text a language cannot tell."""
    if not lang.instruct:
        return []
    out, seen, texts = [], set(), 0
    for r in made(lang):
        if r.kind == "text" and texts >= TEXTS_KEPT:
            continue
        text = render(lang, r)
        if text and text not in seen:
            texts += r.kind == "text"
            seen.add(text)
            done = text_edits(lang, r) if r.kind == "text" else None
            out.append((replace(r, things=named_things(lang, r),
                                done=tuple(e.op for e in done[1]) if done else ()), text))
    return out
