"""Shared wording and exact word matching for book passages and short facts."""

import re
from functools import cache

from nsm.core import yamlio
from nsm.core.realize import LANGS, Language

GAP = "___"
LETTERS = 4              # minimum length of a word chosen for a gap
WORD_PATTERN = r"[^\W\d_]+(?:['’ʼ][^\W\d_]+)*"


@cache
def wordings() -> dict:
    return {code: yamlio.loads((LANGS / code / "book_questions.yaml").read_text(encoding="utf-8"))[0]
            for code in Language.available()}


def fills(excerpt: str, before: str, after: str) -> list[str]:
    """Words that complete `before` ___ `after` to a span of the excerpt."""
    pattern = re.escape(before) + rf"(?<![^\W\d_'’ʼ])({WORD_PATTERN})(?![^\W\d_'’ʼ])" + re.escape(after)
    return [m.group(1) for m in re.finditer(pattern, excerpt)]


def quote(lang: dict, span: str) -> str:
    left, right = lang["quote"]
    return f"{left}{span}{right}"


def gap_questions(code: str, span: str) -> list[str]:
    lang = wordings()[code]
    return [t.format(q=quote(lang, span)) for t in lang["forms"]["gap_open"]]
