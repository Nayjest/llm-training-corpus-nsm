"""Follow-up records: a question whose answer the next one refers to.

    Іван має собаку й ходить до музичної школи. Марія не має собаки.
    > Хто має собаку?
    < Іван.
    > Чи ходить він до музичної школи?
    < Так.

One of the chat kinds (`core/chatfacts.py`): who has a dog is asked and
answered with a name, then a second question about that same person is
asked with a pronoun — the person's own pronoun, by their name's
gender — and answered from their facts. Two more shapes leave the rest
of the question out: «А Мар'ям?», the same of the other one, and «А
хто ще?», of three people. Only the second question's wording depends
on the conversation; its answer comes from the facts as every answer
does, and `nsm.validate` reads both back.
"""

from __future__ import annotations

from nsm.core import chatfacts
from nsm.core.realize import Language


def made() -> list[chatfacts.ChatRecord]:
    return chatfacts.made("followup")


def records(lang: Language) -> list[tuple[chatfacts.ChatRecord, str]]:
    return chatfacts.records(lang, "followup")
