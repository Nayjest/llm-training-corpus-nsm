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
a word means, the calendar, the clock, a question of `known`. Two topics
in a row are of different types, so the chat switches and a reader
learns to follow the newest turn. Most open with a greeting and its
reply, and many close with thanks, «добре» or goodbye (`hello`'s own
lines), so a greeting never derails a chat. `nsm.validate` splits a
conversation back into its parts and finds each among the records of its
type, which their own checks read back.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

from nsm.core import arithmetic, calendar, chatfacts, clock, geography, known, meaning
from nsm.core.realize import Language
from nsm.core.story import Library

TEXTS = ("followup", "unknown", "geography")           # a text and its questions
ASKED = ("arithmetic", "meaning", "calendar", "clock", "known")   # no text
TOPICS = TEXTS + ASKED
RECORDS = 480             # drawn per language; repeats are one in a release
OPENED = 0.6              # how often a chat opens with a greeting
CLOSED = 0.5              # how often it closes with thanks, «добре» or goodbye
WITH_TEXT = 0.7           # how often one topic is a text


@dataclass(frozen=True, slots=True)
class Conversation:
    topics: tuple[tuple[str, int], ...]        # (type, a draw that picks its record)
    opening: chatfacts.ChatRecord | None = None
    closing: chatfacts.ChatRecord | None = None
    said: tuple[tuple[str, object], ...] = ()  # each topic's type and record, once told


def topics(lang: Language) -> dict[str, list[tuple[object, str]]]:
    """The records each topic draws from, as their types tell them; a
    chat kind only with its text and without a system line, which would
    be an instruction in the middle of a chat."""
    return {
        "followup": [(r, t) for r, t in chatfacts.records(lang, "followup") if r.system[1] < 0],
        "unknown": [(r, t) for r, t in chatfacts.records(lang, "unknown")
                    if r.facts and r.system[1] < 0],
        "geography": geography.records(lang),
        "arithmetic": arithmetic.records(lang, Library.load(), random.Random(0)),
        "meaning": [(e, text) for e, _, text in meaning.records(lang)],
        "calendar": calendar.records(lang),
        "clock": clock.records(lang),
        "known": known.records(lang),
    }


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
    return Conversation(tuple((k, rng.randrange(10 ** 6)) for k in kinds), opening, closing)


def made() -> list[Conversation]:
    return [_draw(random.Random(f"conversation:{i}")) for i in range(RECORDS)]


def parts(lang: Language, c: Conversation, drawn: dict | None = None) -> list[tuple[str, object, str]]:
    """Each topic's type, record and text, as its own type tells it."""
    drawn = drawn or topics(lang)
    return [(kind, *drawn[kind][at % len(drawn[kind])]) for kind, at in c.topics]


def render(lang: Language, c: Conversation, drawn: dict | None = None) -> str:
    lines = chatfacts.hello_lines(lang, c.opening) if c.opening else []
    lines += [text for _, _, text in parts(lang, c, drawn)]
    lines += chatfacts.closing_lines(lang, c.closing) if c.closing else []
    return "\n".join(lines)


def records(lang: Language) -> list[tuple[Conversation, str]]:
    """Each conversation with the records it told in this language, for
    what it says (`concepts.conversation_ids`), and its text."""
    drawn = topics(lang)
    return [(replace(c, said=tuple((kind, r) for kind, r, _ in parts(lang, c, drawn))),
             render(lang, c, drawn)) for c in made()]
