"""Records to token sequences: the training stream and the evaluated records.

A record is tokenized on its own and followed by `<|endoftext|>`; a
training sequence starts with `<|endoftext|>` and is filled with whole
records in a shuffled order, the rest padded and left out of the loss.
So every record is read from its start, as at evaluation, and no record
is cut in two. A record longer than the context is dropped (the dot
pictures of `figure`, about 10,000 tokens each).

Each token of a record is either `text` or `answer`: an answer is a line
"< …" after its "<", and the line break or the end of the record that
closes it. Bits per character are counted for both and in all, and an
answer is right when the model's most likely next token is the true one
at each of its tokens, its close included: exactly what greedy decoding
writes after the "<".
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch
from tokenizers import Tokenizer

from training.common import EOS, dataset_file, records

NL = chr(10)


@dataclass
class Record:
    lang: str
    split: str
    index: int                  # its place in the split's file
    text: str
    ids: list[int]              # the record's tokens, without the separators
    starts: list[int]           # each token's first character in `text`
    type: str = ""
    answers: list[tuple[int, int, int]] = field(default_factory=list)
    # (first token, last token + 1, line number) of each answer, in `ids`
    # indexes; the last token may be len(ids): the closing <|endoftext|>

    @property
    def size(self) -> int:
        return len(self.ids) + 1      # with the <|endoftext|> after it


def lines_of(text: str) -> list[tuple[int, int, bool]]:
    """(start, end, is an answer) of each line; `end` is its line break,
    or the end of the text."""
    found, at = [], 0
    for line in text.split("\n"):
        found.append((at, at + len(line), line.startswith("< ")))
        at += len(line) + 1
    return found


def categories(rec: Record) -> np.ndarray:
    """1 where a target is part of an answer, 0 where it is text: one per
    token and one for the closing <|endoftext|>."""
    cat = np.zeros(rec.size, dtype=np.int8)
    for first, last, _ in rec.answers:
        cat[first:last] = 1
    return cat


def char_counts(rec: Record) -> tuple[int, int]:
    """Characters of text and of answers, the separator counted as one
    character of the line it closes."""
    answer = 0
    lines = lines_of(rec.text)
    for start, end, is_answer in lines:
        if is_answer:
            answer += end - start          # after "<": " …" and its line break or end
    total = len(rec.text) + 1
    return total - answer, answer


def encode(tok: Tokenizer, lang: str, split: str, types: dict[str, str] | None = None) -> list[Record]:
    texts = records(lang, split)
    encoded = tok.encode_batch(texts, add_special_tokens=False)
    found = []
    for i, (text, enc) in enumerate(zip(texts, encoded)):
        rec = Record(lang, split, i, text, enc.ids, [s for s, _ in enc.offsets],
                     (types or {}).get(text.strip(NL), ""))
        lines = lines_of(text)
        for number, (start, end, is_answer) in enumerate(lines):
            if not is_answer:
                continue
            first = next(k for k, s in enumerate(rec.starts) if s > start)
            last = next((k for k, s in enumerate(rec.starts) if s > end), len(rec.ids))
            if last == len(rec.ids) and number == len(lines) - 1:
                last += 1                  # the closing <|endoftext|>
            rec.answers.append((first, last, number))
        found.append(rec)
    return found


def types(lang: str, version: str | None = None) -> dict[str, str]:
    """The type of each record, by its text, from records.yaml. Line breaks
    around a text are left out: in datasets 0.1.0, 342 Ukrainian `defrule`
    records end with one, so the .txt file splits it off to the next record."""
    from nsm.core import yamlio
    rows = yamlio.loads(dataset_file(lang, "records.yaml", version))
    return {row["text"].strip(NL): row["type"] for row in rows}


def eos_id(tok: Tokenizer) -> int:
    return tok.token_to_id(EOS)


def packed(recs: list[Record], context: int, eos: int, seed: int, epoch: int) -> tuple[torch.Tensor, float]:
    """One epoch's sequences: (n, context) token ids, -1 where padded; and
    the share of positions that hold tokens."""
    order = list(range(len(recs)))
    random.Random(f"{seed}:{epoch}").shuffle(order)
    rows, row = [], [eos]
    for i in order:
        r = recs[i].ids + [eos]
        if len(row) + len(r) > context:
            rows.append(row + [-1] * (context - len(row)))
            row = [eos]
        row += r
    rows.append(row + [-1] * (context - len(row)))
    seqs = torch.tensor(rows, dtype=torch.int32)
    return seqs, float((seqs >= 0).float().mean())


def fitting(recs: list[Record], context: int) -> list[Record]:
    """The records that fit a sequence with their separators."""
    return [r for r in recs if r.size + 1 <= context]
