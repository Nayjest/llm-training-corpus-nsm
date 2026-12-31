"""Fresh `structured` records for training, drawn while it runs
(docs/proposals/formats.md §8).

The release's 3,000 `structured` records a language are a fixed sample
for whoever reads the datasets. Training reads the type anew instead: each
epoch draws its own records from the run's seed (`nsm.core.structured.fresh`),
as `data.SkillStream` draws the symbolic skills, so a longer run reads more
new records and repeats none. A config turns it on with a share:

    [structured]
    share = 0.07        # of each epoch's tokens, and so about of its rows

and the release's `structured` records then stay out of train (valid and
probe keep them). What keeps a fresh record out of training:

- a record that shows a hold-out of schemas.yaml (§7) — a held schema,
  pair, task–format cell, size or the held-out names — is never drawn: a
  draw with a seed asks for none, and `structured.holds_out` reads each
  record's key and drops one that shows one all the same;
- a record the release would put in valid or probe (`release.split_of`:
  the hash of its text, the held-out names) is dropped, so a fresh record
  is never one that valid holds.

Epoch `e` draws each family from draw `e * SPAN` on, so an epoch's
records depend on the seed, the epoch and the language alone: a resumed
run reads the records it would have read.
"""

from __future__ import annotations

from functools import cache

from training.data import Record, answered

TYPE = "structured"
SPAN = 1_000_000            # draws of a family an epoch may take; epoch e starts at e * SPAN
BATCH = 256                 # records encoded at once


@cache
def _language(lang: str):
    from nsm.core.realize import Language
    return Language.load(lang)


@cache
def _held(lang: str):
    from nsm import release
    return release.Held.of(_language(lang))


def has(lang: str) -> bool:
    """Whether the language has structured records (a structured.yaml)."""
    return bool(_language(lang).structured)


def train_draws(lang: str, seed: int, start: int = 0):
    """(record, text) of each fresh record training may read, in order:
    none shows a hold-out, none falls in the release's valid or probe."""
    from nsm import release
    from nsm.core import structured
    from nsm.core.corpus import Item
    held = _held(lang)
    for r, text in structured.fresh(_language(lang), seed, start):
        if release.split_of(Item(type=TYPE, text=text, tags=r.tags, plain=text), held) == "train":
            yield r, text


def draw(tok, lang: str, seed: int, context: int, *, start: int = 0, records: int | None = None,
         tokens: int | None = None) -> list[Record]:
    """Fresh training records of one language, tokenized and answered as
    the corpus's are: `records` of them, or until they hold `tokens`
    tokens with their separators. A record longer than `context` is left
    out, as `data.fitting` leaves one out of the release's train."""
    if (records is None) == (tokens is None):
        raise ValueError("draw takes records or tokens, one of them")
    found: list[Record] = []
    have = 0
    draws = train_draws(lang, seed, start)

    def full() -> bool:
        return len(found) >= records if records is not None else have >= tokens

    while not full():
        texts = [text for _, (_, text) in zip(range(BATCH), draws)]
        if not texts:
            break
        for text, enc in zip(texts, tok.encode_batch(texts, add_special_tokens=False)):
            rec = answered(Record(lang, "train", len(found), text, enc.ids, [s for s, _ in enc.offsets], TYPE))
            if rec.size + 1 > context:
                continue
            found.append(rec)
            have += rec.size
            if full():
                break
    return found


def release_split(lang: str) -> dict[str, list[tuple[str, frozenset[str]]]]:
    """The release's `structured` records of a language by split, each
    (text, tags): what datasets/ will hold, for a run on datasets that do
    not have the type yet."""
    from nsm import release
    from nsm.core import structured
    from nsm.core.corpus import Item
    held = _held(lang)
    out: dict[str, list] = {"train": [], "valid": [], "probe": []}
    for r, text in structured.iter_records(_language(lang)):
        split = release.split_of(Item(type=TYPE, text=text, tags=r.tags, plain=text), held)
        out[split].append((text, r.tags))
    return out


class Stream:
    """The fresh `structured` records of each epoch: `share` of the epoch's
    tokens, the corpus's being the rest, in equal parts for each language
    that has the type."""

    def __init__(self, tok, langs, context: int, seed: int, share: float):
        if not 0 < share < 1:
            raise ValueError(f"structured.share is a share of the tokens, above 0 and below 1: {share}")
        self.langs = [lang for lang in langs if has(lang)]
        if not self.langs:
            raise ValueError(f"structured: none of {list(langs)} has structured records")
        self.tok, self.context, self.seed, self.share = tok, context, seed, share
        self._last: tuple[tuple, list[Record]] | None = None
        self.drawn: dict[int, int] = {}          # epoch → its records

    def tokens_for(self, corpus_tokens: int) -> int:
        """The structured tokens an epoch of `corpus_tokens` corpus tokens adds."""
        return round(corpus_tokens * self.share / (1 - self.share))

    def epoch(self, e: int, corpus_tokens: int) -> list[Record]:
        """Epoch `e`'s fresh records, for a corpus of `corpus_tokens` tokens."""
        key = (e, corpus_tokens)
        if self._last is None or self._last[0] != key:
            each = max(1, self.tokens_for(corpus_tokens) // len(self.langs))
            recs = [r for lang in self.langs
                    for r in draw(self.tok, lang, self.seed, self.context, start=e * SPAN, tokens=each)]
            self._last = (key, recs)
            self.drawn[e] = len(recs)
        return self._last[1]
