"""Conversation records: a chat that changes topic, as people's chats do.

    > Привіт!
    < Привіт! Я відповідаю на запитання про текст, рахую, … Питай!
    Оксана має собаку. Тарас не має собаки.
    > Хто має собаку?
    < Оксана.
    > 17 + 25
    < 42.
    > Що означає слово «лід»?
    < Щось тверде одного виду. …
    > Дякую!
    < Будь ласка!

Two or three topics, each the whole of a record of another type
(`TOPICS`): at most one a text with its questions — two texts could say
two things of one name — and the rest questions with no text: a sum, what
a word means, the calendar, the clock, a question of `known`, or, half the
time in its place (`ABOUT`), what the corpus knows of a thing, a country or
the world (`about`): «Розкажи про котів», «Чому сніг білий?». Two topics
in a row are of different types, so the chat switches and a reader
learns to follow the newest turn. Most open with a greeting and its
reply, and many close with thanks, «добре» or goodbye (`hello`'s own
lines), so a greeting never derails a chat.

Half end (`RECALL`) with a question about the chat itself, answered
from its earlier turns (`RECALLS`), every kind as often: what the user
asked last, «Що я спитав?» — «Ти спитав: «Яка столиця Польщі?»»; the
question before it, «А що я спитав перед цим?»; the last answer again
on «Повтори.», or quoted on «Що ти відповів?» — «Я відповів:
«Варшава»»; what the user asked first; the first and the last question
on «Про що ми говорили?»; and how many questions they asked, «Скільки
запитань я поставив?» — «Три.», counted in the topics, so a chat that
asks it greets with no question. `nsm.validate` splits a conversation
back into its parts and finds each among the records of its type, which
their own checks read back, and answers a question about the chat again
from the lines before it.

Longer chats keep a thread (lever L4 of docs/proposals/dialogue.md).
Some have a topic more (`LONGER`). Where a text of people's facts
(`followup`, `unknown`) has two topics or more after it, half go back
to it at the end (`BACK`): «А чи має Іван собаку?» — «Так.», a fact of
that text asked again by name, answered from it. And some chats whose
`known` topic names two capitals («Яка столиця Польщі? — Варшава. — А
Італії? — Рим.») ask which came first or last (`CAPITAL`): «Яку
столицю ти назвав першою?» — «Варшаву.». The grammar's
`conversation.back` and `conversation.capital` say them.

A chat's text may also be a story of the scenarios (`STORY`, of
`STORIES`): its text and questions as a story record asks them. Where two
topics or more come after it, half ask one of its questions again at the
end, in the question's first wording (`Language.first_wordings`): «А
скільки чашок у Катерини?» — «Дві чашки.»; that question is not asked
with the text, and a bare follow-up stays with the question it follows.

One in ten (`SWITCHED`) goes on in another language from a topic on: the
user asks in it, the reply follows, and a question about the chat and
the closer are in it too; half of those first ask for it, «Давай далі
англійською.» — "Sure." A question about the chat quotes each earlier
question in the language it was asked in. The topics in the other
language are its own records, told of its own people.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from functools import cache

from nsm.core import about, arithmetic, calendar, chatfacts, clock, geography, known, meaning, names
from nsm.core.realize import Language, capitalized, stopped
from nsm.core.story import Library, Scene, generate, seeded, shown_traits

TEXTS = ("followup", "unknown", "geography", "story")  # a text and its questions
ASKED = ("arithmetic", "meaning", "calendar", "clock", "known")   # no text
TOPICS = TEXTS + ASKED + ("about",)
RECORDS = 2400            # drawn per language; repeats are one in a release
OPENED = 0.6              # how often a chat opens with a greeting
CLOSED = 0.5              # how often it closes with thanks, «добре» or goodbye
WITH_TEXT = 0.7           # how often one topic is a text
RECALL = 0.5              # how often it ends with a question about the chat itself
# how often a question of `known` is one of `about` instead: drawn last,
# so the chats drawn before `about` came keep every other draw
ABOUT = 0.5
RECALLS = ("asked", "repeat", "first", "talked", "before", "said", "count")
# the wordings of each in every language, the same number in all
WORDINGS = {"asked": 4, "repeat": 5, "first": 3, "talked": 3, "before": 3, "said": 3, "count": 3}
HOLE, LAST = "\u2060", "\u2061"     # where the quoted questions go once the wording is filled
SWITCHED = 0.1            # how often a chat goes on in another language from a topic on
ASK_SWITCH = 0.5          # of those, how often the user asks for it first
LONGER = 0.3              # how often a chat has one topic more
BACK = 0.5                # how often a text with two topics after it is asked of again at the end
BACK_STORY = 0.8          # how often a story with two topics after it is
CAPITAL = 0.3             # how often a chat with a `known` topic makes it two capitals and asks which first or last
CAPITALS = ("first", "last")
STORY = 0.4               # how often a chat's text is a story of the scenarios
# the scenarios a chat's story comes from: things and places, giving, asking,
# counting in steps, a thing moved or lent
STORIES = ("on_and_under", "traits_apart", "share", "share_half", "two_gifts", "gift_more",
           "give_eat", "come_and_ask", "refusal", "hide_find",
           # counts that change two or three times, by one person or several
           "give_then_eat", "eat_then_give", "give_back_some", "pass_on", "two_gifts_then_eat",
           # a thing that changes hands or place while someone is away
           "return_thing", "lend_for_a_day", "put_and_take", "false_belief", "moved_while_away")
STORY_SCENES = 40         # scenes of each


@dataclass(frozen=True, slots=True)
class Story:
    """A story a chat tells: a scene of a scenario, by its place in `_stories`."""
    scenario: str
    index: int
    scene: Scene


@cache
def _stories() -> tuple[Story, ...]:
    library = _library()
    return tuple(Story(name, i, generate(library, seeded("conversation:story", name, i), name))
                 for name in STORIES for i in range(STORY_SCENES))


def told_story(lang: Language, s: Story) -> str:
    return lang.render(s.scene, rng=random.Random(f"conversation:story:{s.scenario}:{s.index}"))


def story_splits(lang: Language, s: Story) -> list[tuple[list[str], list[str]]]:
    """Every way the story is told with one of its questions kept for the
    end: its lines without it, and that question in its first wording,
    «А …», with its answer. Never the first question, a bare follow-up
    nor one a bare follow-up follows."""
    lines = told_story(lang, s).split("\n")
    first = told_story(lang.first_wordings(), s).split("\n")
    if len(first) != len(lines):
        return []
    fixed, pattern = lang.bare_lines()

    def bare(line: str) -> bool:
        return line in fixed or bool(pattern.fullmatch(line))

    asked = [k for k, line in enumerate(lines) if line.startswith("> ")]
    g = lang.conversation
    out = []
    for j, k in enumerate(asked):
        if j and not bare(lines[k]) and not (j + 1 < len(asked) and bare(lines[asked[j + 1]])):
            q = first[k][2:].removeprefix(g.get("back_strip", ""))
            out.append((lines[:k] + lines[k + 2:],
                        [f"> {lang._euphonic(geography.told(lang, g['back'].format(q=q[:1].lower() + q[1:])))}",
                         lines[k + 1]]))
    return out


def story_back(lang: Language, s: Story, n: int) -> tuple[list[str], list[str]] | None:
    """One of `story_splits`, by the chat's draw; None where there is none."""
    splits = story_splits(lang, s)
    return splits[n % len(splits)] if splits else None


@dataclass(frozen=True, slots=True)
class Conversation:
    topics: tuple[tuple[str, int], ...]        # (type, a draw that picks its record)
    opening: chatfacts.ChatRecord | None = None
    closing: chatfacts.ChatRecord | None = None
    said: tuple[tuple[str, object], ...] = ()  # each topic's type and record, once told
    recall: str = ""                           # one of RECALLS, asked before the closer; "": none
    recall_wording: int = 0
    switch: int = 0           # the first topic told in another language; 0: none
    other: int = 0            # which other language, of `Language.available()` but this one
    asked: int = -1           # the wording that asks for it, then the reply's; -1: not asked
    back: int = -1            # which fact of the text is asked again at the end; -1: none
    capital: str = ""         # one of CAPITALS: which capital it asks it named; "": none
    capital_wording: int = 0

    @property
    def tags(self) -> frozenset[str]:
        """What the release holds out by (`release.Held.shows`), of each
        story the chat tells: its scenario and the traits its things
        show, as a story record is tagged, so a held-out scene or trait
        stays out of training inside a chat too."""
        return frozenset(tag for kind, said in self.said if isinstance(said, Story)
                         for tag in shown_traits(said.scene.props) | {f"scene:{said.scenario}"})


@cache
def _library() -> Library:
    return Library.load()


class _Pool:
    """Keep the original topic indexes, rendering only the turns a chat uses."""

    def __init__(self, examples: Iterable, tell: Callable):
        self.examples = list(examples)
        self.tell = tell
        self.rendered: dict[int, tuple[object, str]] = {}

    def __len__(self) -> int:
        return len(self.examples)

    def __iter__(self) -> Iterator[tuple[object, str]]:
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, index: int) -> tuple[object, str]:
        if index not in self.rendered:
            self.rendered[index] = self.tell(self.examples[index])
        return self.rendered[index]


def _topic(lang: Language, kind: str) -> list[tuple[object, str]] | _Pool:
    """Keep the entire pool for a topic: the draw indexes it modulo its length."""
    if kind in ("followup", "unknown"):
        # A system instruction cannot come in the middle of a chat.
        eligible = (r for r in chatfacts.made(kind)
                    if r.system[1] < 0 and (kind != "unknown" or r.facts))
        return _Pool(eligible, lambda r: (r, chatfacts.told(lang, r)))
    if kind == "arithmetic":
        library = _library()
        return _Pool(arithmetic.examples(lang, library, random.Random(0)),
                     lambda r: arithmetic.told(lang, library, r))
    if kind == "meaning":
        # a card's own definition: a deeper one is said at a level of its own,
        # which the card alone does not tell (`concepts.conversation_ids`)
        # Ukrainian chat stays in Cyrillic. Latin code names still have
        # their own definition records outside the conversation pool.
        return [(e, text) for e, _, text in meaning.records(lang)
                if e.index == 0 and not (lang.code == "uk" and e.id in {"ascii", "python"})]
    if kind == "story":
        return _Pool(_stories(), lambda s: (s, told_story(lang, s)))
    if kind in ("clock", "calendar"):
        module = clock if kind == "clock" else calendar
        examples = module.questions()
    else:
        module = {"geography": geography, "known": known, "about": about}[kind]
        examples = module.made()
    return _Pool(examples, lambda r: (r, module.render(lang, r)))


def topics(lang: Language) -> dict[str, list[tuple[object, str]]]:
    """Materialize the full lists for callers that ask for all topics."""
    return {kind: list(_topic(lang, kind)) for kind in TOPICS}


def _draw(rng: random.Random) -> Conversation:
    n = rng.choice((2, 3))
    kinds: list[str] = []
    for _ in range(n):
        kinds.append(rng.choice([k for k in ASKED if not kinds or k != kinds[-1]]))
    if rng.random() < WITH_TEXT:
        kinds[rng.randrange(n)] = rng.choice(TEXTS)
    # a text between two of one type keeps them apart, else redraw the second
    for i in range(1, n):
        while kinds[i] == kinds[i - 1]:
            kinds[i] = rng.choice([k for k in ASKED if k != kinds[i - 1]])
    opening = closing = None
    if rng.random() < OPENED:
        opening = chatfacts.ChatRecord("hello", (), (), greeting=rng.randrange(12),
                                       opener=rng.choice(chatfacts.OPENERS),
                                       wording=rng.randrange(12),
                                       reply=(rng.randrange(12), rng.randrange(12)))
    if rng.random() < CLOSED:
        closing = chatfacts.ChatRecord("hello", (), (), closer=rng.choice(("thanks", "ok", "bye")),
                                       closing=(rng.randrange(12), rng.randrange(12)))
    recall = rng.choice(RECALLS) if rng.random() < RECALL else ""
    if recall == "count" and opening is not None and opening.opener:
        opening = replace(opening, opener="")       # the greeting alone: no question to count
    at = [rng.randrange(10 ** 6) for _ in kinds]
    wording = rng.randrange(12)
    kinds = ["about" if k == "known" and rng.random() < ABOUT else k for k in kinds]
    # drawn last, so the chats drawn before the switch came keep every other draw
    switch, other, asked = 0, 0, -1
    if rng.random() < SWITCHED:
        switch, other = rng.randrange(1, n), rng.randrange(1 << 16)
        asked = rng.randrange(12) if rng.random() < ASK_SWITCH else -1
    # lever L4, drawn last so the chats drawn before keep every other draw
    if rng.random() < LONGER:
        kinds.append(rng.choice([k for k in ASKED if k != kinds[-1] and k != "known"]))
        at.append(rng.randrange(10 ** 6))
    back = -1
    texts = [i for i, k in enumerate(kinds) if k in ("followup", "unknown")]
    if texts and len(kinds) - texts[0] > 2 and not switch and rng.random() < BACK:
        back = rng.randrange(12)
    texts = [i for i, k in enumerate(kinds) if k in TEXTS]
    if texts and not switch and rng.random() < STORY:
        kinds[texts[0]], at[texts[0]] = "story", rng.randrange(10 ** 6)
        back = rng.randrange(12) if len(kinds) - texts[0] > 2 and rng.random() < BACK_STORY else -1
    capital, capital_wording = "", 0
    asks = [i for i, k in enumerate(kinds) if k == "known"]
    # the only capitals of the chat: no other topic names cities («Як називається столиця Ірану?»)
    alone = len(asks) == 1 and not any(k in ("geography", "about") for k in kinds)
    if asks and alone and not switch and rng.random() < CAPITAL:
        at[asks[0]] = rng.choice(_two_capitals())
        capital, capital_wording, recall = rng.choice(CAPITALS), rng.randrange(12), ""
    return Conversation(tuple(zip(kinds, at)), opening, closing,
                        recall=recall, recall_wording=wording, switch=switch, other=other, asked=asked,
                        back=back, capital=capital, capital_wording=capital_wording)


@cache
def _two_capitals() -> tuple[int, ...]:
    """Where in `known`'s records one names two capitals: «Яка столиця
    Польщі?», then «А Італії?»."""
    return tuple(i for i, r in enumerate(known.made()) if r.kind == "follow" and r.rel == "capital")


def capitals_of(said) -> list[str]:
    """The capitals a chat's answers name, in order: of each `known` topic
    that asks a capital, and of its follow-up."""
    found = []
    for kind, r in said:
        if kind == "known" and r.kind == "capital":
            found.append(known.value("capital", r.key))
        elif kind == "known" and r.kind == "follow" and r.rel == "capital":
            found += [known.value("capital", r.key), known.value("capital", r.other)]
    return found


def back_lines(lang: Language, r, n: int) -> list[str]:
    """A fact of a text asked again by name at the end of the chat, and
    its answer: «А чи має Іван собаку?» — «Так.»"""
    fact = r.facts[n % len(r.facts)]
    g = lang.conversation
    asked = chatfacts.yes_no_asked(lang, replace(r, plain=False), fact.who, fact.pred)
    asked = asked.removeprefix(g.get("back_strip", ""))
    return [f"> {g['back'].format(q=asked[:1].lower() + asked[1:])}", f"< {chatfacts.yes_no(lang, fact.yes)}"]


def capital_lines(lang: Language, which: str, wording: int, capitals: list[str]) -> list[str]:
    """Which capital the chat named first or last, and that one."""
    asked, reply = chatfacts.variant(lang.conversation["capital"][which], wording)
    city = capitals[0] if which == "first" else capitals[-1]
    said = geography.say(reply, city=lang.geography["cities"][city])
    return [f"> {asked}", f"< {lang.fill(capitalized(said))}"]


def _draws() -> Iterator[Conversation]:
    for i in range(RECORDS):
        yield _draw(random.Random(f"conversation:{i}"))


def made() -> list[Conversation]:
    return list(_draws())


def parts(lang: Language, c: Conversation, drawn: dict | None = None,
          start: int = 0, stop: int | None = None) -> list[tuple[str, object, str]]:
    """Build a topic's pool only when the requested turns first need it."""
    if drawn is None:
        drawn = {}
    found = []
    for kind, at in c.topics[start:stop]:
        if kind not in drawn:
            drawn[kind] = _topic(lang, kind)
        pool = drawn[kind]
        found.append((kind, *pool[at % len(pool)]))
    return found


def other(lang: Language, c: Conversation) -> Language:
    """The language a chat switches to, its names markers."""
    codes = [code for code in Language.available() if code != lang.code]
    return names.marked(Language.load(codes[c.other % len(codes)]))


_DRAWN: dict[str, dict] = {}


def drawn_in(lang: Language, kinds: Iterable[str] = TOPICS) -> dict:
    """Build only the topics used after a switch. The validator asks for all of them."""
    pools = _DRAWN.setdefault(lang.code, {})
    drawn = {}
    for kind in kinds:
        if kind not in pools:
            pools[kind] = _topic(lang, kind)
        drawn[kind] = pools[kind]
    return drawn


def switched(lang: Language, c: Conversation) -> list[tuple[str, object, str, str]]:
    """The topics a chat tells in the other language: type, record, its
    text with the other language's markers, and the text told of people
    of that language's own, drawn by the chat."""
    if not c.switch:
        return []
    theirs = other(lang, c)
    rng = random.Random(f"conversation/{c.topics}/names")
    drawn = drawn_in(theirs, (kind for kind, _ in c.topics[c.switch:]))
    return [(kind, r, text, names.rename(theirs, text, rng))
            for kind, r, text in parts(theirs, c, drawn, c.switch)]


def asking(lang: Language, c: Conversation) -> list[str]:
    """The user asking to go on in the other language, and the reply in it."""
    theirs = other(lang, c)
    request = chatfacts.variant(lang.translate["switch"], c.asked)
    reply = chatfacts.variant(theirs.translate["agree"], c.asked // 3)
    return [f"> {request.format(**{'in': lang.translate['languages'][theirs.code]['in']})}",
            f"< {reply}"]


def render(lang: Language, c: Conversation, drawn: dict | None = None) -> str:
    return _record(lang, c, drawn)[1]


def _record(lang: Language, c: Conversation, drawn: dict | None) -> tuple[Conversation, str]:
    """Use the same selected turns for the text and the concepts it says."""
    mine = parts(lang, c, drawn, stop=c.switch or None)
    theirs = switched(lang, c)
    said = tuple((kind, r) for kind, r, _ in mine) + tuple((kind, r) for kind, r, *_ in theirs)
    told = [text for _, _, text in mine] + [text for *_, text in theirs]
    lines = chatfacts.hello_lines(lang, c.opening) if c.opening else []
    last = other(lang, c) if c.switch else lang
    asked = "\n".join(told[:c.switch]).split("\n") if c.switch and c.asked >= 0 else []
    body = "\n".join(told).split("\n")
    shown = asked + asking(lang, c) + body[len(asked):] if asked else body
    more = []                  # lever L4: the end goes back to the text, or asks which capital
    story = next((r for kind, r in said if kind == "story"), None)
    if c.back >= 0 and story is not None and (split := story_back(lang, story, c.back)):
        # the story told without the question asked again at the end
        shown_story, moved = split
        whole = told_story(lang, story).split("\n")
        for lines_of in {id(shown): shown, id(body): body}.values():     # one list where nothing was asked before
            at = lines_of.index(whole[0])
            lines_of[at:at + len(whole)] = shown_story
        more += moved
    elif c.back >= 0 and story is None:
        r = next(r for kind, r in said if kind in ("followup", "unknown"))
        more += back_lines(lang, r, c.back)
    if c.capital and len(capitals_of(said)) >= 2:
        more += capital_lines(lang, c.capital, c.capital_wording, capitals_of(said))
    lines += shown + more + (recalled(last, c.recall, c.recall_wording, body + more) if c.recall else [])
    lines += chatfacts.closing_lines(last, c.closing) if c.closing else []
    return replace(c, said=said), "\n".join(lines)


def recalled(lang: Language, kind: str, wording: int, before: list[str]) -> list[str]:
    """A question about the chat and its answer, from the lines before it
    (the topics, no greeting): the last question quoted, the one before
    it, the first, the first and the last, the last answer said again or
    quoted, or how many questions there were."""
    asked, reply = chatfacts.variant(lang.conversation[kind], wording)
    asks = [line[2:] for line in before if line.startswith("> ")]
    answer = next(line[2:] for line in reversed(before) if line.startswith("< "))
    if kind == "repeat":
        said = answer
    elif kind == "count":
        said = capitalized(reply.format(n=arithmetic.number(lang, len(asks)))) + "."
    else:
        q = {"asked": asks[-1], "before": asks[-2], "said": answer}.get(kind, asks[0])
        said = quoted(lang, reply, q, asks[-1])
    return [f"> {asked}", f"< {said}"]


def quoted(lang: Language, reply: str, q: str, last: str) -> str:
    """A wording that quotes the user's questions as they were written:
    their own quotes turned into the inner ones (`inner`), a quoted
    sentence's own stop left to the sentence around it, and a «?» kept,
    so the stop goes where the language puts it after one."""
    inner = str.maketrans(dict(lang.conversation.get("inner", [])))

    def slot(text: str, hole: str) -> tuple[str, str]:
        mark = text[-1:] if text[-1:] in "?!." else ""
        return hole + (mark if mark in "?!" else ""), text.translate(inner).removesuffix(mark)

    (q_slot, q_said), (last_slot, last_said) = slot(q, HOLE), slot(last, LAST)
    text = stopped(reply.format(q=q_slot, last=last_slot))
    return lang.fill(text).replace(HOLE, q_said).replace(LAST, last_said)


def iter_records(lang: Language) -> Iterator[tuple[Conversation, str]]:
    """Each conversation with the records it told in this language, for
    what it says (`concepts.conversation_ids`), and its text."""
    drawn: dict = {}
    for c in _draws():
        yield _record(lang, c, drawn)


def records(lang: Language) -> list[tuple[Conversation, str]]:
    return list(iter_records(lang))
