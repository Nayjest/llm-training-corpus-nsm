"""Choose one set of paraphrases for all interventions on the same panel."""
from functools import lru_cache
import random

from .surface import CODES, words

SYMBOLS = "ABCDEFGHJKLMNPRSTUVWXYZ"
LEX = {code: words(code)["panel"] for code in CODES}


def label(code, symbol):
    """Localize the visible label only. The split key keeps its original alphabet."""
    return LEX[code].get("labels", SYMBOLS)[SYMBOLS.index(symbol)]


@lru_cache(maxsize=1024)
def phrases(code, cast):
    # A row pairs both sides of a contrast. Draw the row before using the bit.
    return {key: random.Random(f"panel:{cast}:{key}").choice(options)
            if key not in ("labels", "answers") else options
            for key, options in LEX[code].items()}


def wording(code, panel):
    if isinstance(panel, str):
        return phrases(code, panel)
    cast = {name for fact in panel.facts for name in fact.args[:2]}
    return phrases(code, "".join(sorted(cast)))
