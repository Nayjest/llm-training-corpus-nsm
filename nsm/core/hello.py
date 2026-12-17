"""Hello records: the social turns of a chat.

    > Привіт! Що ти вмієш?
    < Привіт! Я відповідаю на запитання про текст, рахую, кажу, котра година і який день, пояснюю, що означають слова, знаю столиці країн і розповідаю історії. Питай!
    Оксана має собаку. Тарас не має собаки.
    > Хто має собаку?
    < Оксана.
    > Дякую!
    < Будь ласка!

One of the chat kinds (`core/chatfacts.py`). The user greets, asks how
things are, who this is or what it can do. The reply greets back with
the same words where greeted, says what the corpus teaches and invites
a question: it claims no feeling and no persona, since nothing in the
world holds one. The user may close with thanks, sorry, «добре» or
goodbye, and gets a short reply, a goodbye the same words. A record is
an opening, a closer, or a short chat with facts and a question
between them. `nsm.validate` reads the opening, the reply and the
closer back among every one the grammar's `hello` section can say, and
the rest as the other chat kinds.
"""

from __future__ import annotations

from nsm.core import chatfacts
from nsm.core.realize import Language


def made() -> list[chatfacts.ChatRecord]:
    return chatfacts.made("hello")


def records(lang: Language) -> list[tuple[chatfacts.ChatRecord, str]]:
    return chatfacts.records(lang, "hello")
