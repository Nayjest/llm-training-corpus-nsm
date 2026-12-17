"""Hello records: a chat opened with no text.

    > Привіт! Як справи?
    < Привіт! Я відповідаю на запитання про текст. Напиши текст і запитання до нього.
    Оксана має собаку. Тарас не має собаки.
    > Хто має собаку?
    < Оксана.

One of the chat kinds (`core/chatfacts.py`). The user greets, asks how
things are, or asks who this is. The reply greets back with the same
words where greeted, says what it does and asks for a text: it claims
no feeling and no persona, since nothing in the world holds one. Half
of the records go on with the facts and a question the user gives, and
their answer. `nsm.validate` reads the opening and the reply back among
every one the grammar's `hello` section can say, and the rest as the
other chat kinds.
"""

from __future__ import annotations

from nsm.core import chatfacts
from nsm.core.realize import Language


def made() -> list[chatfacts.ChatRecord]:
    return chatfacts.made("hello")


def records(lang: Language) -> list[tuple[chatfacts.ChatRecord, str]]:
    return chatfacts.records(lang, "hello")
