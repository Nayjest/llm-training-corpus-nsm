"""Records that use what a chat adds: an instruction, a follow-up, and
not knowing (§5 of docs/proposals/chat.md).

Three kinds, one shape below: two people and what is said of each (the
facts of `core/logic.py`, said in its sentences), then questions.

- `unknown`: a question the text cannot answer — where someone lives,
  said of no one — answered «невідомо». The answer is computed (no
  sentence of the text says where anyone lives, and the validator
  reads the facts back and checks that), and it teaches not inventing.
- `followup`: a question, its answer naming one of the people, then a
  second question that refers back with a pronoun («А чи грає вона…?»)
  answered from that person's facts. The pronoun is that person's, by
  the gender of their name; the answer still comes from the facts.
- `form`: an instruction about the answer's form first, then the
  question in that form: one word («Хто має собаку?» — «Іван.»), a full
  sentence, or так чи ні. The validator checks the form mechanically
  against the facts.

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

KINDS = ("unknown", "followup", "form")
RECORDS = 240
SYSTEM_SECTIONS = ("from_text", "brief", "unknown")
FORMS = ("one_word", "full_sentence", "yes_no")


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


# --- the facts --------------------------------------------------------------

def name_of(lang: Language, i: int) -> str:
    return lang.names[i % len(lang.names)]["name"]


def _logic_record(r: ChatRecord) -> logic.Record:
    return logic.Record(r.kind, False, r.people, (), r.facts)


def facts_line(lang: Language, r: ChatRecord) -> str:
    return lang.fill(" ".join(logic.fact(lang, _logic_record(r), f) for f in r.facts))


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
    out.append(facts_line(lang, r))
    return out


def yes_no(lang: Language, yes: bool) -> str:
    return lang.answers["yes" if yes else "no"]


# --- what a record asks ------------------------------------------------------

def render(lang: Language, r: ChatRecord) -> str:
    out = opening(lang, r)
    if r.kind == "unknown":
        who = name_of(lang, r.absent if r.absent >= 0 else r.people[r.asked])
        out.append(f"> {lang.fill(lang.unknown['where'].format(name=who))}")
        out.append(f"< {lang.answers['unknown']}")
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
    """RECORDS records of a kind, drawn as `core/logic.py` draws its own."""
    return [_draw(random.Random(f"{kind}:{i}"), kind) for i in range(RECORDS)]


def records(lang: Language, kind: str) -> list[tuple[ChatRecord, str]]:
    return [(r, render(lang, r)) for r in made(kind)]
