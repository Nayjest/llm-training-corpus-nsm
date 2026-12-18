"""Fresh records for a trainer, one at a time, on a split: `draw`
makes a record of any kind in any language without the dataset, and
keeps to the train or the test side of `is_test`."""

from __future__ import annotations

import random
from dataclasses import dataclass
from functools import cache

from nsm.core.realize import Language
from nsm.core.symbolic import _built, canonical_key, is_fact, is_test, turns_of
from nsm.core.symbolic.base import Record


@cache
def _language(code: str) -> Language:
    return Language.load(code)


@dataclass(frozen=True)
class Sample:
    """One record drawn for a trainer. `text` is the record as the corpus
    writes it; `messages` the same as chat messages, as `nsm.chat` reads
    it; `turns` its (question, answer) pairs — one pair for every kind
    but `ring_multiturn`, so `turns[0]` is (prompt, answer)."""
    record: Record
    text: str
    turns: tuple[tuple[str, str], ...]
    key: str
    split: str

    @property
    def kind(self) -> str:
        return self.record.kind

    @property
    def messages(self) -> list[dict]:
        return [m for q, a in self.turns for m in ({"role": "user", "content": q},
                                                    {"role": "assistant", "content": a})]


def draw(kind: str, rng: random.Random, lang: Language | str, split: str = "train") -> Sample:
    """One fresh record of `kind` in `lang` (a Language or its code),
    a train or a test problem as `split` says; a table of facts has
    no split and gives any of its problems."""
    if split not in ("train", "test"):
        raise ValueError(f"split is train or test, not {split!r}")
    fact = is_fact(kind)
    for _ in range(10_000):
        r = _built(kind, rng, rng.randrange(1 << 20))
        if fact or is_test(r) == (split == "test"):
            break
    else:
        raise RuntimeError(f"{kind}: no {split} problem in 10,000 draws")
    language = lang if isinstance(lang, Language) else _language(lang)
    turns = tuple(turns_of(language, r))
    text = "\n".join(f"> {q}\n< {a}" for q, a in turns)
    return Sample(r, text, turns, canonical_key(r), "train" if fact else split)
