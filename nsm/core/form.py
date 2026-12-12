"""Form records: an instruction about the answer's form, then the answer in it.

    Відповідай одним словом.
    Іван має собаку. Марія не має собаки.
    > Хто має собаку?
    < Іван.

One of the chat kinds (`core/chatfacts.py`): the same facts and the
same computed answer, asked for in one of three forms — one word, a
full sentence, or так чи ні. The instruction is the record's first
line, a system turn in all but markup (`nsm.chat` reads it as one);
`nsm.validate` checks the form the answer keeps against the facts.
"""

from __future__ import annotations

from nsm.core import chatfacts
from nsm.core.realize import Language


def made() -> list[chatfacts.ChatRecord]:
    return chatfacts.made("form")


def records(lang: Language) -> list[tuple[chatfacts.ChatRecord, str]]:
    return chatfacts.records(lang, "form")
