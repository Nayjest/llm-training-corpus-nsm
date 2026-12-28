"""The word-form dictionaries the book vocabulary is built from.

A one-off step, like `build.py`: the dictionaries stay in the ignored
`nsm/lexicon/data/`, and what is taken from them is written into the
language data (`nsm/langs/<code>/senses.yaml`), which generation reads.

- uk: VESUM (`data/vesum.txt.bz2`, `python -m nsm.lexicon.build --fetch`);
- en: no dictionary; a word's lemma is the shortest of its regular
  endings off (`-s`, `-es`, `-ies`, `-ed`, `-ing`) that the books also
  write, or the one of `IRREGULAR`.

`lemmas(code)` maps a word as the books write it, in lower case, to the
(lemma, part of speech) pairs it can be a form of.
"""

from __future__ import annotations

import bz2
from collections import defaultdict
from functools import cache
from pathlib import Path
from typing import Callable

DATA = Path(__file__).resolve().parent / "data"
VESUM = DATA / "vesum.txt.bz2"
# VESUM tags of forms that are no standard written ones
SKIP = (":arch", ":rare", ":bad", ":alt", ":slang", ":subst")

IRREGULAR = {
    "was": "be", "were": "be", "is": "be", "are": "be", "been": "be", "being": "be", "am": "be",
    "had": "have", "has": "have", "having": "have", "did": "do", "does": "do", "done": "do",
    "went": "go", "gone": "go", "goes": "go", "said": "say", "says": "say", "made": "make",
    "came": "come", "saw": "see", "seen": "see", "knew": "know", "known": "know", "took": "take",
    "taken": "take", "gave": "give", "given": "give", "found": "find", "thought": "think",
    "told": "tell", "became": "become", "left": "leave", "felt": "feel", "brought": "bring",
    "began": "begin", "begun": "begin", "kept": "keep", "held": "hold", "stood": "stand",
    "heard": "hear", "let": "let", "meant": "mean", "met": "meet", "ran": "run", "paid": "pay",
    "sat": "sit", "spoke": "speak", "spoken": "speak", "lay": "lie", "led": "lead", "grew": "grow",
    "grown": "grow", "lost": "lose", "fell": "fall", "fallen": "fall", "sent": "send", "built": "build",
    "understood": "understand", "drew": "draw", "drawn": "draw", "broke": "break", "broken": "break",
    "spent": "spend", "rose": "rise", "risen": "rise", "drove": "drive", "driven": "drive",
    "bought": "buy", "wore": "wear", "worn": "wear", "chose": "choose", "chosen": "choose",
    "sought": "seek", "threw": "throw", "thrown": "throw", "caught": "catch", "dealt": "deal",
    "won": "win", "forgot": "forget", "forgotten": "forget", "struck": "strike", "fought": "fight",
    "taught": "teach", "ate": "eat", "eaten": "eat", "slept": "sleep", "wrote": "write",
    "written": "write", "sang": "sing", "sung": "sing", "flew": "fly", "flown": "fly",
    "hid": "hide", "hidden": "hide", "shook": "shake", "shaken": "shake", "woke": "wake",
    "bore": "bear", "born": "bear", "borne": "bear", "swore": "swear", "tore": "tear",
    "torn": "tear", "hung": "hang", "shot": "shoot", "fed": "feed", "fled": "flee", "bent": "bend",
    "lit": "light", "laid": "lay", "sold": "sell", "stuck": "stick", "wept": "weep", "swept": "sweep",
    "men": "man", "women": "woman", "children": "child", "feet": "foot", "teeth": "tooth",
    "mice": "mouse", "geese": "goose", "people": "person", "lives": "life", "wives": "wife",
    "knives": "knife", "leaves": "leaf", "halves": "half", "selves": "self", "wolves": "wolf",
    "better": "good", "best": "good", "worse": "bad", "worst": "bad", "less": "little",
    "least": "little", "more": "much", "most": "much", "further": "far", "farther": "far",
}


@cache
def vesum(words: frozenset[str]) -> dict[str, frozenset[tuple[str, str]]]:
    """VESUM's lemmas of these words: form → {(lemma, part of speech)}."""
    found: dict[str, set[tuple[str, str]]] = defaultdict(set)
    lemma: tuple[str, str] = ("", "")
    with bz2.open(VESUM, "rt", encoding="utf-8") as handle:
        for raw in handle:
            body = raw.split("#")[0].rstrip()
            parts = body.split()
            if len(parts) < 2:
                continue
            form, tag = parts[0], parts[1]
            if body[0] not in " \t":
                lemma = (form, tag.split(":")[0] + (":prop" if ":prop" in tag else ""))
            low = form.lower().replace("’", "'").replace("ʼ", "'")
            if low in words and not any(s in tag for s in SKIP):
                found[low].add(lemma)
    return {w: frozenset(ls) for w, ls in found.items()}


def english(counts: dict[str, int]) -> Callable[[str], list[tuple[str, str]]]:
    """A lemma is the most common of a word's regular stems the books
    write as often as a tenth of the word itself: "looked" is "look", but
    "always" stays "always" though the books also write "alway"."""
    def lemma(w: str) -> list[tuple[str, str]]:
        if w in IRREGULAR:
            return [(IRREGULAR[w], "")]
        candidates = []
        if w.endswith("ies") and len(w) > 4:
            candidates.append(w[:-3] + "y")
        if w.endswith("es") and len(w) > 3:
            candidates.append(w[:-2])
        if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
            candidates.append(w[:-1])
        for end in ("ed", "ing"):
            if w.endswith(end) and len(w) > len(end) + 2:
                stem = w[:-len(end)]
                candidates += [stem + "e", stem]
                if len(stem) > 2 and stem[-1] == stem[-2]:
                    candidates.append(stem[:-1])
                if end == "ed" and stem.endswith("i"):
                    candidates.append(stem[:-1] + "y")
        found = [c for c in candidates if counts.get(c, 0) * 10 >= counts.get(w, 0)]
        if found:
            return [(max(found, key=lambda c: counts.get(c, 0)), "")]
        return [(w, "")]
    return lemma


def lemmas(code: str, words: frozenset[str] | None = None) -> Callable[[str], list[tuple[str, str]]]:
    """A word as the books write it → the (lemma, part of speech) pairs it
    can be a form of; a word no dictionary knows is its own lemma. A name
    the dictionary knows only as a name has none."""
    from nsm.lexicon import books
    counts = books.tokens(code)
    words = words if words is not None else frozenset(counts)
    if code == "en":
        return english(counts)
    if code == "uk":
        table = vesum(words)

        def uk(w: str) -> list[tuple[str, str]]:
            w = w.replace("’", "'").replace("ʼ", "'")
            found = sorted(table.get(w, ()))
            common = [l for l in found if not l[1].endswith(":prop")]
            if found and not common:
                return []
            return common or [(w, "")]
        return uk
    raise SystemExit(f"no dictionary for {code}")
