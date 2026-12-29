"""Unknown records: asked what the text does not say, answered so.

    Іван має собаку. Марія не ходить до музичної школи.
    > Де живе Іван?
    < Невідомо.

One of the chat kinds (`core/chatfacts.py`): facts about two people,
then where one of them — or someone not there at all — lives, which
nothing in the text says. As many have no text at all, as a chat may
open: where someone lives, a yes-no about them, or who does something
(«Хто говорить французькою?»). The answer is `lang.answers["unknown"]`,
computed by there being no such sentence; `nsm.validate` reads the
facts back and checks the question is of that kind.
"""

from __future__ import annotations

from nsm.core import chatfacts
from nsm.core.realize import Language


def made() -> list[chatfacts.ChatRecord]:
    return chatfacts.made("unknown")


def records(lang: Language) -> list[tuple[chatfacts.ChatRecord, str]]:
    return chatfacts.records(lang, "unknown")


def marks(lang: Language, r: chatfacts.ChatRecord, text: str) -> tuple:
    """The answer that it is not known (corpus.Mark), where a reader who
    answers from a fact of another person, or of nothing, names
    something instead."""
    from nsm.core.corpus import contrast
    said = chatfacts.unknown_answer(lang, r)
    answers = [line[2:] for line in text.split("\n") if line.startswith("< ")]
    return tuple(contrast("unknown", n) for n, a in enumerate(answers) if a == said)
