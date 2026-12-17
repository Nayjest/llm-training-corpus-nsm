"""Records that use what a chat adds: an instruction, a follow-up, and
not knowing (§5 of docs/proposals/chat.md).

Three kinds, one shape below: two people and what is said of each (the
facts of `core/logic.py`, said in its sentences), then questions.

- `unknown`: a question the text cannot answer — where someone lives,
  said of no one — answered «невідомо». The answer is computed (no
  sentence of the text says where anyone lives, and the validator
  reads the facts back and checks that), and it teaches not inventing.
  As many again have no text at all, as a chat opens with a question
  about someone no one has told of: where they live, a yes-no about
  them, or who does something (`ASKING`) — «Чи має Тарас собаку? —
  Невідомо».
- `followup`: a question, then one that refers back to it, in one of
  three shapes (`SHAPES`), answered from the facts:
  - a pronoun: «Хто має собаку? — Іван. — Чи ходить він до музичної
    школи?» The pronoun is that person's, by the gender of their name;
  - `and`, the same question of another person with only the name:
    «Чи має Іван собаку? — Так. — А Мар'ям?» — yes, no, or «невідомо»
    where nothing is said of her and that;
  - `else`, three people, and of each it is said whether they have it:
    «Чи має Іван собаку? — Так. — А хто ще? — Оксана», or «Більше
    ніхто»; after a name, half of them ask «А ще?» — «Більше ніхто».
  A fact said of someone the sentence before already said it of is said
  with `too`: «Оксана теж має собаку», «Тарас теж не має собаки».
- `form`: an instruction about the answer's form first, then the
  question in that form: one word («Хто має собаку?» — «Іван.»), a full
  sentence, or так чи ні. The validator checks the form mechanically
  against the facts.

- `hello`: the social turns of a chat. The user greets, asks how things
  are, who this is or what it can do; the reply greets back with the
  same words where greeted, says what the corpus teaches — questions
  about a text, counting, the time and the days, what words mean,
  capitals, stories — and invites a question. It claims no feeling and
  no persona: «Як справи?» gets no «Добре». The user may also thank,
  say sorry, say «Добре» or goodbye, each with its short reply, a
  goodbye with the same words. Some records are a whole short chat:
  a greeting, facts and a question, the answer, then thanks or goodbye.

Half the records of `unknown` and `followup` open with a system line
drawn from the grammar's `chat` wordings (answer from the text, answer
briefly, say you do not know); half have none, so no model depends on
one. A `form` record's instruction is its system line, worded by the
form it asks for. In the corpus text these lines are plain first lines,
as the `logic` rule already is; `nsm.chat` reads them back as system
turns. Answers are computed from the facts here and read back by
`nsm.validate`, as everywhere.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from nsm.core import logic
from nsm.core.names import PEOPLE
from nsm.core.realize import Language

KINDS = ("unknown", "followup", "form", "hello")
RECORDS = 240                             # of each kind, and of each shape of `followup`
SHAPES = ("", "and", "else")              # `followup`: a pronoun, the same of another, who else
SYSTEM_SECTIONS = ("from_text", "brief", "unknown")
FORMS = ("one_word", "full_sentence", "yes_no")
ASKING = ("where", "yesno", "who")       # `unknown` with no text: what is asked
OPENERS = ("", "how", "who", "what")     # `hello`: a greeting alone, how things are, who
                                         # this is, what it can do
CLOSERS = ("thanks", "sorry", "ok", "bye")    # `hello`: what the user says to close
# the reply to each closer: its own wordings, or the user's own words (a goodbye)
CLOSINGS = {"thanks": "welcome", "sorry": "never_mind", "ok": "ok_back", "bye": "bye"}
GREETED = 0.7                            # `hello`: how often an opening greets first
HELLO_RECORDS = 480                      # `hello`: records drawn; repeats are one in a release


@dataclass(frozen=True, slots=True)
class ChatRecord:
    kind: str
    people: tuple[int, ...]               # the names, by place in the record
    facts: tuple[logic.Fact, ...]
    asked: int = 0                        # the person asked of (into `people`)
    absent: int = -1                      # `unknown`: a name not in `people`, asked of
    pred: str = ""                        # the predicate first asked of
    pred2: str = ""                       # `followup`: the predicate asked of next
    form: str = ""                        # `form`: the form the answer is asked in
    system: tuple[str, int] = ("", -1)    # a `chat` wording: section and variant
    shape: str = ""                       # `followup`: one of SHAPES
    other: int = -1                       # `and`: the person asked of next (into `people`)
    again: bool = False                   # `else`: «А ще?» after the name
    wording: int = 0                      # `and`, `else`: which variant of the follow-up
    asking: str = ""                      # `unknown` with no text: one of ASKING;
                                          # `hello` with facts: «who» or «yesno»
    greeting: int = -1                    # `hello`: the greeting's variant; -1: none
    opener: str = ""                      # `hello`: one of OPENERS; "" with no greeting: none
    reply: tuple[int, int] = (0, 0)       # `hello`: the variants of what it does and the invitation
    closer: str = ""                      # `hello`: one of CLOSERS, said last; "": none
    closing: tuple[int, int] = (0, 0)     # `hello`: the variants of the closer and its reply


# --- the facts --------------------------------------------------------------

def name_of(lang: Language, i: int) -> str:
    return lang.names[i % len(lang.names)]["name"]


def _logic_record(r: ChatRecord) -> logic.Record:
    return logic.Record(r.kind, False, r.people, (), r.facts)


def facts_line(lang: Language, r: ChatRecord) -> str:
    """The facts, a person's in one sentence; a sentence of one fact that
    an earlier one said of someone else says it with `too`: «Іван має
    собаку. Оксана теж має собаку», not the same words twice."""
    said = logic.facts_said(lang, _logic_record(r), r.facts)
    by_person = list(dict.fromkeys(f.who for f in r.facts))
    if len(said) != len(by_person):        # a grammar that says each fact on its own
        return lang.fill(" ".join(said))
    seen: set[tuple[str, bool]] = set()
    for k, who in enumerate(by_person):
        own = [f for f in r.facts if f.who == who]
        if len(own) == 1 and (own[0].pred, own[0].yes) in seen and "too" in lang.followup:
            said[k] = too(lang, r, own[0])
        seen |= {(f.pred, f.yes) for f in own}
    return lang.fill(" ".join(said))


def too(lang: Language, r: ChatRecord, f: logic.Fact) -> str:
    """A fact said again of another: «Оксана теж має собаку.», «Tom does
    not have a dog either.»"""
    return lang.followup["too" if f.yes else "too_not"].format(
        name=name_of(lang, r.people[f.who]), p=lang.logic["predicates"][f.pred])


def fact_of(r: ChatRecord, who: int, pred: str) -> logic.Fact:
    return next(f for f in r.facts if f.who == who and f.pred == pred)


def system_line(lang: Language, r: ChatRecord) -> str | None:
    if r.system[1] < 0:
        return None
    return lang.fill(lang.chat[r.system[0]][r.system[1]])


def opening(lang: Language, r: ChatRecord) -> list[str]:
    """The lines before the questions: a system line where the record has
    one (a `chat` wording, or a `form` record's instruction), then the facts."""
    out = []
    if r.kind == "form":
        out.append(lang.fill(lang.form[r.form]))
    elif (said := system_line(lang, r)) is not None:
        out.append(said)
    if r.facts:                           # `unknown` may have no text at all
        out.append(facts_line(lang, r))
    return out


def yes_no(lang: Language, yes: bool | None) -> str:
    return lang.answers["unknown" if yes is None else "yes" if yes else "no"]


def said_of(r: ChatRecord, who: int, pred: str) -> bool | None:
    """What the facts say of a person and a predicate; None if nothing."""
    return next((f.yes for f in r.facts if f.who == who and f.pred == pred), None)


def also(r: ChatRecord) -> list[int]:
    """`else`: the others of whom the facts say the predicate."""
    return [i for i in range(len(r.people)) if i != r.asked and said_of(r, i, r.pred)]


def variant(found: str | list[str], n: int) -> str:
    return found if isinstance(found, str) else found[n % len(found)]


# --- what a record asks ------------------------------------------------------

def hello_lines(lang: Language, r: ChatRecord) -> list[str]:
    """The user's opening and the reply: the same greeting back where
    greeted, what the one who answers does, and an invitation to ask.
    None where the record opens with no greeting and no question."""
    if r.greeting < 0 and not r.opener:
        return []
    g = lang.hello
    greeting = [variant(g["greetings"], r.greeting)] if r.greeting >= 0 else []
    said = greeting + ([variant(g[r.opener], r.wording)] if r.opener else [])
    reply = greeting + [variant(g["does"], r.reply[0]), variant(g["asks"], r.reply[1])]
    return [f"> {lang.fill(' '.join(said))}", f"< {lang.fill(' '.join(reply))}"]


def closing_lines(lang: Language, r: ChatRecord) -> list[str]:
    """What the user says last and the reply: «Дякую!» — «Будь ласка!»;
    a goodbye gets the same words back."""
    if not r.closer:
        return []
    g = lang.hello
    said = variant(g[r.closer], r.closing[0])
    reply = said if r.closer == "bye" else variant(g[CLOSINGS[r.closer]], r.closing[1])
    return [f"> {lang.fill(said)}", f"< {lang.fill(reply)}"]


def render(lang: Language, r: ChatRecord) -> str:
    if r.kind == "hello":
        out = hello_lines(lang, r)
        if not r.facts:
            return "\n".join(out + closing_lines(lang, r))
        out.append(facts_line(lang, r))
        if r.asking == "who":
            who = name_of(lang, r.people[r.asked])
            out.append(f"> {lang.fill(lang.followup['who'].format(p=lang.logic['predicates'][r.pred]['sg']))}")
            out.append(f"< {lang.fill(who + '.')}")
        else:
            out.append(f"> {logic.ask(lang, _logic_record(r), logic.Question(r.asked, r.pred))}")
            out.append(f"< {yes_no(lang, said_of(r, r.asked, r.pred))}")
        return "\n".join(out + closing_lines(lang, r))
    out = opening(lang, r)
    if r.kind == "unknown" and r.asking in ("yesno", "who"):
        if r.asking == "yesno":
            asked = lang.logic["predicates"][r.pred]["ask"].format(name=name_of(lang, r.absent))
        else:
            asked = lang.followup["who"].format(p=lang.logic["predicates"][r.pred]["sg"])
        out.append(f"> {lang.fill(asked)}")
        out.append(f"< {lang.answers['unknown']}")
    elif r.kind == "unknown":
        who = name_of(lang, r.absent if r.absent >= 0 else r.people[r.asked])
        out.append(f"> {lang.fill(lang.unknown['where'].format(name=who))}")
        out.append(f"< {lang.answers['unknown']}")
    elif r.kind == "followup" and r.shape:
        g = lang.followup
        out.append(f"> {logic.ask(lang, _logic_record(r), logic.Question(r.asked, r.pred))}")
        out.append(f"< {yes_no(lang, said_of(r, r.asked, r.pred))}")
        if r.shape == "and":
            name = name_of(lang, r.people[r.other])
            out.append(f"> {lang.fill(variant(g['and'], r.wording).format(name=name))}")
            out.append(f"< {yes_no(lang, said_of(r, r.other, r.pred))}")
        else:                              # else
            more = also(r)
            out.append(f"> {lang.fill(variant(g['else'], r.wording))}")
            out.append(f"< {lang.fill(name_of(lang, r.people[more[0]]) + '.') if more else g['nobody_else']}")
            if r.again:
                out.append(f"> {lang.fill(variant(g['again'], r.wording))}")
                out.append(f"< {g['nobody_else']}")
    elif r.kind == "followup":
        who = name_of(lang, r.people[r.asked])
        out.append(f"> {lang.fill(lang.followup['who'].format(p=lang.logic['predicates'][r.pred]['sg']))}")
        out.append(f"< {lang.fill(who + '.')}")
        gender = lang.names[r.people[r.asked] % len(lang.names)]["gender"]
        pronoun = lang.pronouns["subj"][gender]
        following = lang.logic["predicates"][r.pred2]["ask"].format(name=pronoun)
        out.append(f"> {lang.fill(following)}")
        out.append(f"< {yes_no(lang, fact_of(r, r.asked, r.pred2).yes)}")
    else:                                  # form
        who = name_of(lang, r.people[r.asked])
        if r.form == "one_word":
            out.append(f"> {lang.fill(lang.form['who'].format(p=lang.logic['predicates'][r.pred]['sg']))}")
            out.append(f"< {lang.fill(who + '.')}")
        elif r.form == "full_sentence":
            out.append(f"> {lang.fill(logic.ask(lang, _logic_record(r), logic.Question(r.asked, r.pred)))}")
            out.append(f"< {lang.fill(logic.fact(lang, _logic_record(r), fact_of(r, r.asked, r.pred)))}")
        else:                              # yes_no
            asked = lang.form["true_ask"].format(name=who, p=lang.logic["predicates"][r.pred]["sg"])
            out.append(f"> {lang.fill(asked)}")
            out.append(f"< {yes_no(lang, fact_of(r, r.asked, r.pred).yes)}")
    return "\n".join(out)


# --- the draw -----------------------------------------------------------------

def _system(rng: random.Random) -> tuple[str, int]:
    if rng.random() < 0.5:
        return ("", -1)
    return (rng.choice(SYSTEM_SECTIONS), rng.randrange(2))


def _shuffled(rng: random.Random, facts: list[logic.Fact]) -> tuple[logic.Fact, ...]:
    rng.shuffle(facts)
    return tuple(facts)


def _and(rng: random.Random) -> ChatRecord:
    """The same question of another: yes, no or not said, a third each;
    where it is not said, that person is named by another fact."""
    people = tuple(rng.sample(range(PEOPLE), 2))
    system = _system(rng)
    p, q = rng.sample(logic.PREDICATES, 2)
    asked = rng.randrange(2)
    other = 1 - asked
    outcome = rng.choice((True, False, None))
    facts = [logic.Fact(asked, p, rng.random() < 0.5)]
    if outcome is None:
        facts.append(logic.Fact(other, q, rng.random() < 0.5))
    else:
        facts.append(logic.Fact(other, p, outcome))
        if rng.random() < 0.5:             # one of them does one thing more
            facts.append(logic.Fact(rng.randrange(2), q, rng.random() < 0.5))
    return ChatRecord("followup", people, _shuffled(rng, facts), asked, pred=p, system=system,
                      shape="and", other=other, wording=rng.randrange(2))


def _else(rng: random.Random) -> ChatRecord:
    """Who else: three people, the predicate said of each; one more has
    it or nobody does, half and half; after a name, «А ще?» half of the
    time."""
    people = tuple(rng.sample(range(PEOPLE), 3))
    system = _system(rng)
    p, q = rng.sample(logic.PREDICATES, 2)
    asked = rng.randrange(3)
    more = rng.choice([i for i in range(3) if i != asked]) if rng.random() < 0.5 else -1
    facts = [logic.Fact(i, p, i in (asked, more)) for i in range(3)]
    if rng.random() < 0.5:                 # one of them does one thing more
        facts.append(logic.Fact(rng.randrange(3), q, rng.random() < 0.5))
    return ChatRecord("followup", people, _shuffled(rng, facts), asked, pred=p, system=system,
                      shape="else", again=more >= 0 and rng.random() < 0.5,
                      wording=rng.randrange(2))


def _no_text(rng: random.Random) -> ChatRecord:
    """A question with no text before it: of someone, or who does
    something; nothing is said, so nothing is known."""
    asking = rng.choice(ASKING)
    return ChatRecord("unknown", (), (), absent=rng.randrange(PEOPLE), system=_system(rng),
                      pred=rng.choice(logic.PREDICATES) if asking != "where" else "",
                      asking=asking)


def _hello(rng: random.Random) -> ChatRecord:
    """Social turns, in one of three shapes, a third each: an opening and
    its reply; a closer alone and its reply; or a short chat — an
    opening, facts and a question (who has what, or a yes-no of a
    person), the answer, and a closer."""
    greeted = rng.random() < GREETED
    opened = dict(greeting=rng.randrange(12) if greeted else -1,
                  opener=rng.choice(OPENERS) if greeted else rng.choice(OPENERS[1:]),
                  wording=rng.randrange(12), reply=(rng.randrange(12), rng.randrange(12)))
    closed = dict(closer=rng.choice(CLOSERS), closing=(rng.randrange(12), rng.randrange(12)))
    shape = rng.randrange(3)
    if shape == 0:
        return ChatRecord("hello", (), (), **opened)
    if shape == 1:
        return ChatRecord("hello", (), (), **closed)
    opened |= closed
    opened["closer"] = rng.choice(("thanks", "thanks", "ok", "bye"))   # after an answer
    people = tuple(rng.sample(range(PEOPLE), 2))
    p, q = rng.sample(logic.PREDICATES, 2)
    asked = rng.randrange(2)
    asking = rng.choice(("who", "yesno"))
    if asking == "who":                    # one has it and the other not: one name answers
        facts = [logic.Fact(asked, p, True), logic.Fact(1 - asked, p, False)]
    else:
        facts = [logic.Fact(asked, p, rng.random() < 0.5), logic.Fact(1 - asked, q, rng.random() < 0.5)]
    return ChatRecord("hello", people, _shuffled(rng, facts), asked, pred=p, asking=asking, **opened)


def _draw(rng: random.Random, kind: str) -> ChatRecord:
    people = tuple(rng.sample(range(PEOPLE), 2))
    system = _system(rng) if kind != "form" else ("", -1)
    if kind == "followup":
        pred, pred2 = rng.sample(logic.PREDICATES, 2)
        asked = rng.randrange(2)
        facts = _shuffled(rng, [logic.Fact(asked, pred, True),
                                logic.Fact(1 - asked, pred, False),
                                logic.Fact(asked, pred2, rng.random() < 0.5)])
        return ChatRecord(kind, people, facts, asked, pred=pred, pred2=pred2, system=system)
    if kind == "form":
        form = rng.choice(FORMS)
        asked = rng.randrange(2)
        if form == "one_word":
            pred = rng.choice(logic.PREDICATES)
            facts = _shuffled(rng, [logic.Fact(asked, pred, True),
                                    logic.Fact(1 - asked, pred, False)])
        else:
            pred, other = rng.sample(logic.PREDICATES, 2)
            facts = _shuffled(rng, [logic.Fact(asked, pred, rng.random() < 0.5),
                                    logic.Fact(1 - asked, other, rng.random() < 0.5)])
        return ChatRecord(kind, people, facts, asked, pred=pred, form=form)
    # unknown
    first, second = rng.sample(logic.PREDICATES, 2)
    facts = _shuffled(rng, [logic.Fact(0, first, rng.random() < 0.5),
                            logic.Fact(1, second, rng.random() < 0.5)])
    if rng.random() < 0.5:
        absent = rng.choice([i for i in range(PEOPLE) if i not in people])
        return ChatRecord(kind, people, facts, 0, absent=absent, system=system)
    return ChatRecord(kind, people, facts, rng.randrange(2), system=system)


def made(kind: str) -> list[ChatRecord]:
    """RECORDS records of a kind, drawn as `core/logic.py` draws its own;
    `followup` has RECORDS of each shape, the pronoun ones first."""
    if kind == "hello":
        return [_hello(random.Random(f"hello:{i}")) for i in range(HELLO_RECORDS)]
    found = [_draw(random.Random(f"{kind}:{i}"), kind) for i in range(RECORDS)]
    if kind == "unknown":
        found += [_no_text(random.Random(f"unknown:none:{i}")) for i in range(RECORDS)]
    if kind == "followup":
        found += [_and(random.Random(f"followup:and:{i}")) for i in range(RECORDS)]
        found += [_else(random.Random(f"followup:else:{i}")) for i in range(RECORDS)]
    return found


def records(lang: Language, kind: str) -> list[tuple[ChatRecord, str]]:
    return [(r, render(lang, r)) for r in made(kind)]
