"""Records that use what a chat adds: an instruction, a follow-up, and
not knowing (§5 of docs/proposals/chat.md).

Three kinds, one shape below: two people and what is said of each (the
facts of `core/logic.py`, said in its sentences), then questions.

- `unknown`: a question the text cannot answer — where someone lives,
  said of no one; a yes-no of what is not said of a person; who does
  what is said of no one (`ASKING`) — answered that it is not known.
  The answer is computed (no sentence of the text says it, and the
  validator reads the facts back and checks that), and it teaches not
  inventing. As many again have no text at all, as a chat opens with a
  question about someone no one has told of — «Чи має Тарас собаку? —
  Невідомо». Where someone lives is asked in several wordings
  (`unknown.where`), and the answer in one of the grammar's
  `unknown.answers`, by what the system line asks: «Невідомо.», «Не
  знаю.», or what is not known said again as a clause («Невідомо, де
  живе Тарас.», `unknown.what`).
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
  - `correct`, the user correcting whom they asked of: «Чи має Іван
    собаку? — Так. — Ні, я про Мар'ям. — Ні.», the same question of
    the other one, as `and` asks it but in the words of a correction
    (lever L4 of docs/proposals/dialogue.md);
  - `back`, a pronoun two turns back: «Хто має собаку? — Іван. — Чи
    співає Мар'ям у хорі? — Так. — Чи ходить він до музичної школи?»;
    the two are of different genders, so «він» can only be Іван.
  A fact said of someone the sentence before already said it of is said
  with `too`: «Оксана теж має собаку», «Тарас теж не має собаки».

A fact's predicate and a question's are said in forms of their own
(core/logic.py `words`): «Іван тримає собаку» may be asked «Чи має
Іван собаку?», «У Оксани є собака» answered of «Хто має собаку?».

Facts are said as people put them in a chat (`COMPACT`): two people
next to each other, one fact each of one predicate, share one sentence —
«Іван і Оксана мають собаку», «Ні Іван, ні Оксана не мають собаки»,
«Іван має собаку, а Оксана ні», «…, а Оксана не має». A question is
asked in several wordings (`phrasing`): «Хто має собаку?», «Хто з них
має собаку?», «А хто має собаку?», and the predicate's own, answered
in their own form («У кого є собака? — У Івана.», «Чий собака? —
Івана.»); a yes-no also as a chat asks it, with no «чи» (`plain`):
«Іван має собаку?».
- `form`: an instruction about the answer's form first, then the
  question in that form: one word («Хто має собаку?» — «Іван.»), a full
  sentence, or так чи ні. The validator checks the form mechanically
  against the facts.

- `hello`: the social turns of a chat, the opening typed as people type
  it in three of ten («привіт, як справи»). The user greets, asks how things
  are, who this is or what it can do; the reply greets back with the
  same words where greeted; to how things are it says all is well,
  «Усе гаразд, дякую.»; to who this is or what it can do it says what
  the corpus teaches — questions about a text, counting, the time and
  the days, what words mean, capitals, stories; then it invites a
  question. Asked what it likes or feels, «Ти любиш тепло?», «Ти
  сумуєш?», it says one plain thing in several wordings: «Я програма, у
  мене немає ні вподобань, ні почуттів. А ти?». Asked its name or
  whether it is a person, «Як твоє ім'я?», «Ти людина?», it says it
  has no name, or is none, being a program («У мене немає імені: я
  програма.»), then what the corpus teaches. Asked which languages it
  speaks, «Якими мовами ти говориш?», it names every language of the
  corpus, as the grammar's `tongues` names them, its own first: «Я
  говорю українською, англійською, …». The user may also thank,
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

A quarter of the records of `unknown`, `followup` and `form` type their
first question as people type it, lower case and with no final mark
(`TYPED_TURN`), as `hello` types its opening; one typed question in
five also has one slip in a word of its wording (core/typos.py).
"""

from __future__ import annotations

import random
import re
import zlib
from dataclasses import dataclass, replace
from functools import cache

from nsm.core import draws, logic, typos
from nsm.core.names import PEOPLE, gender
from nsm.core.realize import Language, casual, listed

KINDS = ("unknown", "followup", "form", "hello")
RECORDS = 400                             # of each kind, and of each shape of `followup`
SHAPES = ("", "and", "else", "correct", "back")   # `followup`: a pronoun, the same of another,
                                         # who else, a correction, a pronoun two turns back
SYSTEM_SECTIONS = ("from_text", "brief", "unknown")
FORMS = ("one_word", "full_sentence", "yes_no")
ASKING = ("where", "yesno", "who")       # `unknown` with no text: what is asked
OPENERS = ("", "how", "who", "what", "likes", "name", "human", "languages")
                                         # `hello`: a greeting alone, how things are, who this is,
                                         # what it can do, what it likes, its name, whether it is a
                                         # person, which languages it speaks
# `hello`: the first words of the reply to each opener that has its own,
# drawn by the reply's first variant
REPLIES = ("does", "fine", "no_likes", "no_name", "not_human", "speaks")
CLOSERS = ("thanks", "sorry", "ok", "bye")    # `hello`: what the user says to close
# the reply to each closer: its own wordings, or the user's own words (a goodbye)
CLOSINGS = {"thanks": "welcome", "sorry": "never_mind", "ok": "ok_back", "bye": "bye"}
GREETED = 0.7                            # `hello`: how often an opening greets first
HELLO_RECORDS = 480                      # `hello`: records drawn; repeats are one in a release
COMPACT = 0.5                            # facts said in a shared sentence where they can be
PLAIN = 0.4                              # a yes-no asked with no «чи», where the language has it
TYPED = 0.3                              # `hello`: an opening typed as people type it, «привіт, як справи»
TYPED_TURN = 0.25                        # `form`, `followup`, `unknown`: the first question typed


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
    other: int = -1                       # `and`, `correct`, `back`: the person asked of next (into `people`)
    again: bool = False                   # `else`: «А ще?» after the name
    wording: int = 0                      # `and`, `else`: which variant of the follow-up
    asking: str = ""                      # `unknown` with no text: one of ASKING;
                                          # `hello` with facts: «who» or «yesno»
    greeting: int = -1                    # `hello`: the greeting's variant; -1: none
    opener: str = ""                      # `hello`: one of OPENERS; "" with no greeting: none
    reply: tuple[int, int] = (0, 0)       # `hello`: the variants of what it does and the invitation
    closer: str = ""                      # `hello`: one of CLOSERS, said last; "": none
    closing: tuple[int, int] = (0, 0)     # `hello`: the variants of the closer and its reply
    phrasing: int = 0                     # which wording asks who (`who_wordings`)
    plain: bool = False                   # a yes-no asked with no «чи»: «Іван має собаку?»
    typed: bool = False                   # `hello`: the opening typed as people type it
    asks: int = 0                         # the form its questions say a predicate in (logic.words)
    answer: int = 0                       # `unknown`: which wording of `unknown.answers` answers
    between: str = ""                     # `back`: the predicate asked of the other one in between


# --- the facts --------------------------------------------------------------

def name_of(lang: Language, i: int) -> str:
    return lang.names[i % len(lang.names)]["name"]


def and_asked(lang: Language, i: int, wording: int) -> str:
    """The same question of another person: «А Мар'ям?»; `dat` for a
    frame that takes the name in the dative: «Und was ist mit Herrn
    Fuchs?»"""
    entry = lang.names[i % len(lang.names)]
    return lang.fill(variant(lang.followup["and"], wording).format(
        name=entry["name"], dat=entry.get("dat", entry["name"])))


def corrected(lang: Language, i: int, wording: int) -> str:
    """The user correcting whom they asked of: «Ні, я про Мар'ям.»,
    the name as the wording takes it (`obj`, else as it is)."""
    entry = lang.names[i % len(lang.names)]
    return lang.fill(variant(lang.followup["correct"], wording).format(
        name=entry["name"], obj=entry.get("obj", entry["name"]), dat=entry.get("dat", entry["name"])))


def _logic_record(r: ChatRecord) -> logic.Record:
    return logic.Record(r.kind, False, r.people, (), r.facts)


def compact(r: ChatRecord) -> int:
    """Whether the record says facts in a shared sentence where it can
    (-1: not), and which wording: drawn by the facts themselves, so the
    record read back from its text draws the same."""
    key = repr(sorted((r.people[f.who], f.pred, f.yes) for f in r.facts))
    n = zlib.crc32(key.encode("utf-8"))
    return n // 7 if (n % 1000) / 1000 < COMPACT else -1


def facts_line(lang: Language, r: ChatRecord) -> str:
    """The facts, a person's in one sentence; two people of one fact each
    and one predicate, next to each other, in one where the record draws
    so (`paired`); a sentence of one fact that an earlier one said of
    someone else says it with `too`: «Іван має собаку. Оксана теж має
    собаку», not the same words twice."""
    said = logic.facts_said(lang, _logic_record(r), r.facts)
    by_person = list(dict.fromkeys(f.who for f in r.facts))
    if len(said) != len(by_person):        # a grammar that says each fact on its own
        return lang.fill(" ".join(said))
    pair = compact(r) if "both" in lang.followup else -1
    seen: set[tuple[str, bool]] = set()
    out, k = [], 0
    while k < len(by_person):
        own = [f for f in r.facts if f.who == by_person[k]]
        theirs = [f for f in r.facts if k + 1 < len(by_person) and f.who == by_person[k + 1]]
        if (pair >= 0 and len(own) == len(theirs) == 1 and own[0].pred == theirs[0].pred
                and logic.own(lang, own[0]) is None    # the pair says the first's words
                and not {(f.pred, f.yes) for f in own + theirs} & seen):
            out.append(paired(lang, r, own[0], theirs[0], pair))
            seen |= {(f.pred, f.yes) for f in own + theirs}
            k += 2
            continue
        if len(own) == 1 and (own[0].pred, own[0].yes) in seen and "too" in lang.followup:
            out.append(too(lang, r, own[0]))
        else:
            out.append(said[k])
        seen |= {(f.pred, f.yes) for f in own}
        k += 1
    return lang.fill(" ".join(out))


def paired(lang: Language, r: ChatRecord, first: logic.Fact, second: logic.Fact, n: int) -> str:
    """Two people's facts of one predicate in one sentence: «Іван і
    Оксана мають собаку», «Іван має собаку, а Оксана ні»; a wording that
    needs the verb alone (`v`) only where the predicate has one."""
    g, p = lang.followup, logic.words(lang, first.pred, first.form)
    if first.yes == second.yes:
        key = "both" if first.yes else "both_not"
    else:
        key = "contrast" if second.yes else "contrast_not"
    wordings = [w for w in ([g[key]] if isinstance(g[key], str) else g[key])
                if all(k in p for k in re.findall(r"\{p\[(\w+)\]\}", w))]
    a = logic.fact(lang, _logic_record(r), first).removesuffix(".")
    return wordings[n % len(wordings)].format(
        a=a if key.startswith("contrast") else name_of(lang, r.people[first.who]),
        b=name_of(lang, r.people[second.who]), name=name_of(lang, r.people[second.who]), p=p)


def who_wordings(lang: Language, pred: str, n: int = 0) -> list[tuple[str, str]]:
    """Every way a chat asks who of a predicate in its form n, with the
    form of its answer: the language's own («Хто {p}?» — «{name}.») and
    the predicate's («У кого є собака?» — «У {gen}.»)."""
    p = logic.words(lang, pred, n)
    own = [(w.format(p=p["sg"]), "{name}.") for w in variant_list(lang.followup["who"])]
    return own + [(ask, answer) for ask, answer in p.get("who", [])]


def who_said(lang: Language, r: ChatRecord, person: int) -> tuple[str, str]:
    """Who has it, asked in the record's wording, and the person who does."""
    found = who_wordings(lang, r.pred, r.asks)
    asked, answer = found[r.phrasing % len(found)]
    entry = lang.names[person % len(lang.names)]
    return lang.fill(asked), lang.fill(answer.format(name=entry["name"], gen=entry.get("gen", entry["name"])))


def yes_no_asked(lang: Language, r: ChatRecord, who: int, pred: str) -> str:
    """A yes-no of a person, with «чи» or, where the record asks so and
    the language has it, without."""
    if r.plain and "yesno" in lang.followup:
        return lang.fill(lang.followup["yesno"].format(name=name_of(lang, r.people[who]),
                                                       p=logic.words(lang, pred, r.asks)))
    return logic.ask(lang, _logic_record(r), logic.Question(who, pred, form=r.asks))


def too(lang: Language, r: ChatRecord, f: logic.Fact) -> str:
    """A fact said again of another: «Оксана теж має собаку.», «Tom does
    not have a dog either.»"""
    return lang.followup["too" if f.yes else "too_not"].format(
        name=name_of(lang, r.people[f.who]), p=logic.words(lang, f.pred, f.form))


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


def variant_list(found: str | list[str]) -> list[str]:
    return [found] if isinstance(found, str) else list(found)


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
    opened = casual(lang.fill(" ".join(said))) if r.typed else lang.fill(" ".join(said))
    # «Як справи?» — «Усе гаразд, дякую.»; what it can do only when asked
    # who it is or what it can do; a greeting alone, the invitation
    # «Як твоє ім'я?» — «У мене немає імені: я програма.», then what it does
    told = {"how": [variant(g["fine"], r.reply[0])], "who": [variant(g["does"], r.reply[0])],
            "what": [variant(g["does"], r.reply[0])],
            "name": [variant(g["no_name"], r.reply[0]), variant(g["does"], r.reply[0])],
            "human": [variant(g["not_human"], r.reply[0]), variant(g["does"], r.reply[0])],
            "languages": [spoken(lang, r.reply[0])],
            }.get(r.opener, [])
    if r.opener == "likes":            # «Ти любиш тепло?» — no likes, and «А ти?» back
        return [f"> {opened}", f"< {lang.fill(' '.join(greeting + [variant(g['no_likes'], r.reply[0])]))}"]
    reply = greeting + told + [variant(g["asks"], r.reply[1])]
    return [f"> {opened}", f"< {lang.fill(' '.join(reply))}"]


def spoken(lang: Language, n: int) -> str:
    """Every language of the corpus, as this one names them after «я
    говорю», in the grammar's order: «Я говорю українською, англійською,
    іспанською, польською, німецькою й французькою.»"""
    g = lang.hello
    corpus = set(Language.available())
    names = [said for code, said in g["tongues"].items() if code in corpus]
    return variant(g["speaks"], n).format(list=listed(names, g["and"]))


@cache
def reply_table(code: str) -> dict[str, frozenset[str]]:
    """Every reply the grammar allows to each line a user says in `hello`:
    an opening («Привіт! Як справи?» — the same greeting back, all is
    well, each invitation) or a closer («Дякую!» — «Будь ласка!», «Нема
    за що!»). A checker counts any of them right, not only the one a
    record drew (`training/evaluate.py`)."""
    lang = Language.load(code)
    g = lang.hello
    if not g:
        return {}

    def count(key: str) -> int:
        return len(variant_list(g.get(key, [])))

    found: dict[str, set[str]] = {}
    for gi in [-1, *range(count("greetings"))]:
        for op in OPENERS:
            for w in range(count(op) if op else 1):
                if gi < 0 and not op:
                    continue
                opened = ChatRecord("hello", (), (), greeting=gi, opener=op, wording=w)
                replies = {hello_lines(lang, replace(opened, reply=(d, a)))[1][2:]
                           for d in range(max(count(key) for key in REPLIES))
                           for a in range(count("asks"))}
                for typed in (False, True):
                    said = hello_lines(lang, replace(opened, typed=typed))[0][2:]
                    found.setdefault(said, set()).update(replies)
    for c in CLOSERS:
        for n in range(count(c)):
            for m in range(count(CLOSINGS[c]) if c != "bye" else 1):
                said, reply = closing_lines(lang, ChatRecord("hello", (), (), closer=c, closing=(n, m)))
                found.setdefault(said[2:], set()).add(reply[2:])
    return {k: frozenset(v) for k, v in found.items()}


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
            asked, answer = who_said(lang, r, r.people[r.asked])
            out += [f"> {asked}", f"< {answer}"]
        else:
            out.append(f"> {yes_no_asked(lang, r, r.asked, r.pred)}")
            out.append(f"< {yes_no(lang, said_of(r, r.asked, r.pred))}")
        return "\n".join(out + closing_lines(lang, r))
    out = opening(lang, r)
    if r.kind == "unknown":
        out.append(f"> {unknown_asked(lang, r)}")
        out.append(f"< {unknown_answer(lang, r)}")
    elif r.kind == "followup" and r.shape == "back":
        asked, answer = who_said(lang, r, r.people[r.asked])
        out += [f"> {asked}", f"< {answer}"]
        out.append(f"> {yes_no_asked(lang, r, r.other, r.between)}")
        out.append(f"< {yes_no(lang, said_of(r, r.other, r.between))}")
        gender = lang.names[r.people[r.asked] % len(lang.names)]["gender"]
        following = logic.asked_of(lang, r.pred2, r.asks, {"name": lang.pronouns["subj"][gender]})
        out.append(f"> {lang.fill(following)}")
        out.append(f"< {yes_no(lang, fact_of(r, r.asked, r.pred2).yes)}")
    elif r.kind == "followup" and r.shape:
        g = lang.followup
        out.append(f"> {yes_no_asked(lang, r, r.asked, r.pred)}")
        out.append(f"< {yes_no(lang, said_of(r, r.asked, r.pred))}")
        if r.shape in ("and", "correct"):
            asked = and_asked if r.shape == "and" else corrected
            out.append(f"> {asked(lang, r.people[r.other], r.wording)}")
            out.append(f"< {yes_no(lang, said_of(r, r.other, r.pred))}")
        else:                              # else
            more = also(r)
            out.append(f"> {lang.fill(variant(g['else'], r.wording))}")
            out.append(f"< {lang.fill(name_of(lang, r.people[more[0]]) + '.') if more else g['nobody_else']}")
            if r.again:
                out.append(f"> {lang.fill(variant(g['again'], r.wording))}")
                out.append(f"< {g['nobody_else']}")
    elif r.kind == "followup":
        asked, answer = who_said(lang, r, r.people[r.asked])
        out += [f"> {asked}", f"< {answer}"]
        gender = lang.names[r.people[r.asked] % len(lang.names)]["gender"]
        pronoun = lang.pronouns["subj"][gender]
        following = logic.asked_of(lang, r.pred2, r.asks, {"name": pronoun})
        out.append(f"> {lang.fill(following)}")
        out.append(f"< {yes_no(lang, fact_of(r, r.asked, r.pred2).yes)}")
    else:                                  # form
        who = name_of(lang, r.people[r.asked])
        words = logic.words(lang, r.pred, r.asks)
        if r.form == "one_word":
            out.append(f"> {lang.fill(lang.form['who'].format(p=words['sg']))}")
            out.append(f"< {lang.fill(who + '.')}")
        elif r.form == "full_sentence":
            # the answer says the fact in the words it is asked in
            out.append(f"> {lang.fill(logic.ask(lang, _logic_record(r), logic.Question(r.asked, r.pred, form=r.asks)))}")
            out.append(f"< {lang.fill(logic.fact(lang, _logic_record(r), replace(fact_of(r, r.asked, r.pred), form=r.asks)))}")
        else:                              # yes_no
            asked = lang.form["true_ask"].format(name=who, p=words["sg"])
            out.append(f"> {lang.fill(asked)}")
            out.append(f"< {yes_no(lang, fact_of(r, r.asked, r.pred).yes)}")
    return "\n".join(out)


def _unknown_of(r: ChatRecord) -> int:
    """The name an `unknown` question asks of: one not in the text, or
    one of the text's people."""
    return r.absent if r.absent >= 0 else r.people[r.asked]


def unknown_asked(lang: Language, r: ChatRecord) -> str:
    """What an `unknown` record asks: where someone lives, in one of the
    wordings of `unknown.where`; a yes-no of a person; who does something."""
    if r.asking == "yesno":
        entry = lang.names[_unknown_of(r) % len(lang.names)]
        return lang.fill(logic.asked_of(lang, r.pred, r.asks,
                                        {"name": entry["name"], "gen": entry.get("gen", entry["name"])}))
    if r.asking == "who":
        return lang.fill(variant(lang.followup["who"], r.phrasing).format(
            p=logic.words(lang, r.pred, r.asks)["sg"]))
    entry = lang.names[_unknown_of(r) % len(lang.names)]
    return lang.fill(variant(lang.unknown["where"], r.wording).format(
        name=entry["name"], gen=entry.get("gen", entry["name"])))


def answers_of(lang: Language, r: ChatRecord) -> list[str]:
    """The wordings an `unknown` record may answer in, by what its system
    line asks: that it is not known, that one does not know, briefly; or,
    with no such line, any of those after a text or with none."""
    found = lang.unknown.get("answers", {})
    if r.system[0] == "unknown" and r.system[1] >= 0:
        key = ("dont_know", "unknown")[r.system[1] % 2]
    elif r.system[0] == "brief" and r.system[1] >= 0:
        key = "brief"
    else:
        key = "told" if r.facts else "asked"
    return variant_list(found.get(key, [lang.answers["unknown"]]))


def unknown_answer(lang: Language, r: ChatRecord) -> str:
    """That it is not known, in the record's wording; one with {what}
    says again what is not known, as a clause: «Невідомо, де живе Іван.»"""
    what = lang.unknown.get("what", {})
    clause = ""
    if "{what}" in (said := variant(answers_of(lang, r), r.answer)):
        entry = lang.names[_unknown_of(r) % len(lang.names)]
        clause = what[r.asking or "where"].format(
            name=entry["name"], p=logic.words(lang, r.pred, r.asks) if r.pred else {})
    return lang.fill(said.format(what=clause))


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


def _correct(rng: random.Random) -> ChatRecord:
    """A correction: drawn as `and` is, worded as the user correcting
    whom they asked of."""
    r = _and(rng)
    return replace(r, shape="correct", wording=rng.randrange(12))


def _back(rng: random.Random) -> ChatRecord:
    """A pronoun two turns back: who has it — one of the two, of
    different genders; a yes-no of the other by name; then a yes-no of
    the first by their pronoun."""
    first = rng.randrange(PEOPLE)
    other = rng.choice([i for i in range(PEOPLE) if gender(i) != gender(first)])
    people = (first, other) if rng.random() < 0.5 else (other, first)
    asked = people.index(first)
    system = _system(rng)
    p, q, then = rng.sample(logic.PREDICATES, 3)
    facts = [logic.Fact(asked, p, True), logic.Fact(1 - asked, p, False),
             logic.Fact(1 - asked, q, rng.random() < 0.5), logic.Fact(asked, then, rng.random() < 0.5)]
    return ChatRecord("followup", people, _shuffled(rng, facts), asked, pred=p, pred2=then, system=system,
                      shape="back", other=1 - asked, between=q)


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
    # unknown: where someone lives, a yes-no of what is not said of a
    # person, or who does what is said of no one
    first, second = rng.sample(logic.PREDICATES, 2)
    facts = _shuffled(rng, [logic.Fact(0, first, rng.random() < 0.5),
                            logic.Fact(1, second, rng.random() < 0.5)])
    asking = rng.choice(ASKING)
    if asking == "who":
        pred = rng.choice([p for p in logic.PREDICATES if p not in (first, second)])
        return ChatRecord(kind, people, facts, 0, system=system, pred=pred, asking=asking)
    if asking == "yesno":
        asked = rng.randrange(2)
        pred = rng.choice([p for p in logic.PREDICATES if p != (first, second)[asked]])
        return ChatRecord(kind, people, facts, asked, system=system, pred=pred, asking=asking)
    if rng.random() < 0.5:
        absent = rng.choice([i for i in range(PEOPLE) if i not in people])
        return ChatRecord(kind, people, facts, 0, absent=absent, system=system, asking=asking)
    # of one of them, not one who is said to live by the sea
    asked = rng.choice([i for i in range(2) if not said_of(ChatRecord(kind, people, facts), i, "town")])
    return ChatRecord(kind, people, facts, asked, system=system, asking=asking)


def _phrased(r: ChatRecord, key: str) -> ChatRecord:
    """How its questions are put, drawn apart from the rest of the record
    so it moves no other draw: which wording asks who, whether a yes-no
    comes with no «чи», the form each fact and the questions say a
    predicate in (core/logic.py `words`); for `unknown`, which wording
    asks where and which answers."""
    rng = draws.rng(f"phrasing:{key}")
    r = replace(r, phrasing=rng.randrange(12), plain=rng.random() < PLAIN,
                typed=rng.random() < (TYPED if r.kind == "hello" else TYPED_TURN))
    r = replace(r, facts=tuple(replace(f, form=rng.randrange(logic.WORDINGS)) for f in r.facts),
                asks=rng.randrange(logic.WORDINGS))
    if r.kind == "unknown":
        r = replace(r, wording=rng.randrange(60), answer=rng.randrange(60))
    return r


def made(kind: str) -> list[ChatRecord]:
    """RECORDS records of a kind, drawn as `core/logic.py` draws its own;
    `followup` has RECORDS of each shape, the pronoun ones first."""
    if kind == "hello":
        return [_phrased(_hello(draws.rng(f"hello:{i}")), f"hello:{i}") for i in range(HELLO_RECORDS)]
    found = [_phrased(_draw(draws.rng(f"{kind}:{i}"), kind), f"{kind}:{i}") for i in range(RECORDS)]
    if kind == "unknown":
        found += [_phrased(_no_text(draws.rng(f"unknown:none:{i}")), f"unknown:none:{i}")
                  for i in range(RECORDS)]
    if kind == "followup":
        found += [_phrased(_and(draws.rng(f"followup:and:{i}")), f"followup:and:{i}")
                  for i in range(RECORDS)]
        found += [_phrased(_else(draws.rng(f"followup:else:{i}")), f"followup:else:{i}")
                  for i in range(RECORDS)]
        found += [_phrased(_correct(draws.rng(f"followup:correct:{i}")), f"followup:correct:{i}")
                  for i in range(RECORDS)]
        found += [_phrased(_back(draws.rng(f"followup:back:{i}")), f"followup:back:{i}")
                  for i in range(RECORDS)]
    return found


def told(lang: Language, r: ChatRecord) -> str:
    return as_typed(lang, r, render(lang, r))


def records(lang: Language, kind: str) -> list[tuple[ChatRecord, str]]:
    return [(r, told(lang, r)) for r in made(kind)]


def as_typed(lang: Language, r: ChatRecord, text: str) -> str:
    """A typed record's first question as people type it, in lower case
    with no final mark (`hello` types its opening itself), one time in
    five with one slip in a frame word (core/typos.py)."""
    if not r.typed or (r.kind == "hello" and r.greeting < 0 and not r.opener):
        return text
    lines = text.split("\n")
    i = next(n for n, line in enumerate(lines) if line.startswith("> "))
    said = lines[i][2:] if r.kind == "hello" else casual(lines[i][2:])
    lines[i] = "> " + typos.slipped(said, frame(lang.code, r.kind), repr(r), typos.lexicon(lang.code),
                                    euphonic=lang._euphonic)
    return "\n".join(lines)


@cache
def frame(code: str, kind: str) -> frozenset[str]:
    """The frame words of a kind's questions, which a typed one may slip
    in: the wordings' own words, not the names."""
    lang = Language.load(code)
    if kind == "hello":
        return typos.steady(lang, typos.vocabulary([lang.hello.get(k, []) for k in ("greetings", *OPENERS) if k]))
    return typos.steady(lang, typos.vocabulary([lang.logic, lang.followup, lang.form, lang.unknown]))
