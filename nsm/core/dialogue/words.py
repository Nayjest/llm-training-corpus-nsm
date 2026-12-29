"""The shared surface vocabulary. The last variant of a move is probe-only."""
from functools import cache
import re

from nsm.core import yamlio
from nsm.core.realize import LANGS, Language

CODES = ("de", "en", "es", "fr", "pl", "uk")
MOVES = frozenset("""
    other other_m other_f fix vague before after zero_m zero_f instead flip
    train1 train2 repair1 repair2 step1 step2 step3 more1 more2 more3
    reverse translate recall1 recall2 return next1 next2 next3
""".split())


@cache
def words(code):
    if code not in CODES:
        raise ValueError(f"No dialogue resources for {code}")
    forms, = yamlio.loads((LANGS / code / "dialogue.yaml").read_text("utf-8"))
    return forms


def upper(text):
    return text[0].upper() + text[1:]


def surface(code, key, rng, novel=False, **values):
    choices = words(code)[key]
    if key in MOVES:
        choices = choices[-1:] if novel else choices[:-1]
    elif novel:
        raise ValueError(f"No reserved phrasing for {key}")
    template = rng.choice(choices)
    line = template.format(**values)
    return Language.load(code)._euphonic(line) if key in PERSON else line


PERSON = frozenset("stock now then other fix moved".split())


def normalize(template):
    # Same frame for every name, number, item, language and case ending.
    return " ".join(re.findall(r"\w+", re.sub(r"\{\w+\}", " slot ", template).casefold()))


def spelling(code, text):
    # Compare prepositions in the form before euphony.
    variants = Language.load(code).naming.get("variants", {})
    return " ".join(variants.get(w, w) for w in text.split()) if variants else text


def labels(code, dest):
    lang = words(code)["languages"][CODES.index(dest)]
    return dict(lang=lang, Lang=upper(lang))


def name_slots(a, b, giver, p):
    g, r = (b, a) if giver else (a, b)
    return dict(a=a["name"], b=b["name"], ag=a["gen"], bg=b["gen"],
                ao=a["obj"], bo=b["obj"], giver=g["name"], giverg=g["gen"],
                receiver=r["name"], rg=r["gen"], to=r["dat"],
                p=p["name"], po=p["obj"], pg=p["gen"])
