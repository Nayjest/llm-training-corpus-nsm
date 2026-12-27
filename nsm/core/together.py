"""Facts about one subject said in one sentence (PRINCIPLES 14).

A record that says one fact per sentence reads like a list: «Тодора
народилася пізніше, ніж Станіслав. Тодора народилася раніше, ніж
Джулія. Тодора народилася раніше, ніж Галка.» A person says it once:
«Тодора народилася пізніше, ніж Станіслав, але раніше, ніж Джулія й
Галка.» So the facts of the one-pass records that compare or describe
(`measure`, `geography`, `relation`, the people of `logic` and the chat
records) are told by subject:

- the facts about one subject come together, in the order the first of
  them comes, and make one sentence: its subject is named once;
- facts of the same verb share it, their objects listed: «раніше, ніж
  Джулія й Галка»;
- two verbs are joined by the section's `joined` templates: `and`
  («співає в хорі й має собаку»), `but` where the second turns the
  other way («читає щодня, але не встає рано»). A section without them
  says each fact on its own, as before.

The words are the record type's own: `whole` says a part with its
subject, `tail` without it, and both list the objects of one verb. What
is joined is the record's to say (`Told`); how the joined sentence
sounds is the language's grammar. `nsm.validate` reads a sentence back
by trying the facts of one subject that say it (`read`).
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from typing import Callable, Hashable


@dataclass(frozen=True, slots=True)
class Told:
    fact: object
    subject: Hashable          # facts of one subject are told in one sentence
    verb: Hashable = None      # facts of one verb share it, their objects listed
    sign: bool = True          # a change of sign between two verbs takes `but`


def grouped(items: list[Told]) -> list[list[Told]]:
    """The facts by subject, each subject where its first fact is."""
    order = list(dict.fromkeys(t.subject for t in items))
    return [[t for t in items if t.subject == s] for s in order]


def sentence(group: list[Told], whole: Callable[[list], str], tail: Callable[[list], str],
             joined: dict) -> str:
    """One subject's facts as one clause, without its stop: the first
    verb with the subject (`whole`), each next without it (`tail`), each
    with the facts of its verb."""
    verbs = list(dict.fromkeys(t.verb for t in group))
    parts = [[t.fact for t in group if t.verb == v] for v in verbs]
    signs = [next(t.sign for t in group if t.verb == v) for v in verbs]
    text = whole(parts[0])
    for k in range(1, len(parts)):
        key = "but" if signs[k] != signs[k - 1] and "but" in joined else "and"
        text = joined[key].format(a=text, b=tail(parts[k]))
    return text


def sentences(items: list[Told], whole: Callable[[list], str], tail: Callable[[list], str],
              joined: dict | None) -> list[str]:
    """Every subject's sentence, without stops; one fact a sentence where
    the grammar has no way to join them."""
    if not joined or "and" not in joined:
        return [whole([t.fact]) for t in items]
    return [sentence(group, whole, tail, joined) for group in grouped(items)]


def read(text: str, known: dict, told: Callable[[list], str], subject: Callable,
         most: int = 3) -> list | None:
    """The facts one sentence says (with its stop), read back: a fact
    `known` says on its own, or two to `most` facts of one subject that
    `told` says together as exactly this sentence. A sentence names its
    subject first and keeps the last word of each fact («…, але легший
    за ліжко»), so only facts whose own sentence starts with its first
    word and ends in a word it has are tried. None if no facts say it."""
    if text in known:
        return [known[text]]
    # words split at an apostrophe: an elided «d'Isabelle» of a fact
    # said alone is «Isabelle» in a list («de Léa et Isabelle»)
    opens, words = text.split(" ", 1)[0], set(re.findall(r"\w+", text))
    fits = [f for said, f in known.items() if said.split(" ", 1)[0] == opens
            and re.findall(r"\w+", said)[-1] in words]
    for first in fits:
        pool = [f for f in fits if f != first and subject(f) == subject(first)]
        for n in range(1, min(most, len(pool) + 1)):
            for more in itertools.permutations(pool, n):
                if told([first, *more]) == text:
                    return [first, *more]
    return None
