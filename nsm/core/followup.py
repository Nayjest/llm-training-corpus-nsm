"""Follow-up records: a question whose answer the next one refers to.

    Іван має собаку. Марія не має собаки. Іван ходить до музичної школи.
    > Хто має собаку?
    < Іван.
    > Чи ходить вона до музичної школи?
    < Ні.

One of the chat kinds (`core/chatfacts.py`): who has a dog is asked and
answered with a name, then a second question about that same person is
asked with a pronoun — the person's own pronoun, by their name's
gender — and answered from their facts. Only the second question's
wording depends on the conversation; its answer comes from the facts
as every answer does, and `nsm.validate` reads both back.
"""

from __future__ import annotations

from nsm.core import chatfacts
from nsm.core.realize import Language


def made() -> list[chatfacts.ChatRecord]:
    return chatfacts.made("followup")


def records(lang: Language) -> list[tuple[chatfacts.ChatRecord, str]]:
    return chatfacts.records(lang, "followup")
