"""Records to token sequences: the training stream and the evaluated records.

A record is tokenized on its own and followed by `<|endoftext|>`; a
training sequence starts with `<|endoftext|>` and is filled with whole
records in a shuffled order until the next record does not fit, the
rest padded and left out of the loss. Tokenizing once and keeping the
ids on disk (`encode`'s cache, keyed by the tokenizer and the texts)
saves re-encoding a dataset that did not change.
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

import hashlib
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from training.common import CHECKPOINTS, EOS, dataset_file, records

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


def _cache_path(tok: Tokenizer, lang: str, split: str, texts: list[str]) -> Path:
    """Where `encode` keeps tokenized texts: keyed by the tokenizer and
    every text, so a changed dataset or tokenizer never reads stale ids."""
    h = hashlib.sha256()
    h.update(tok.to_str().encode("utf-8"))
    h.update(lang.encode("utf-8"))
    h.update(split.encode("utf-8"))
    for text in texts:
        h.update(text.encode("utf-8"))
        h.update(b"\n\x00")
    return CHECKPOINTS / "_encode_cache" / f"{lang}-{split}-{h.hexdigest()}.npz"


def _load_cached(path: Path, n: int) -> list[tuple[list[int], list[int], list[tuple[int, int, int]]]] | None:
    try:
        z = np.load(path)
        ids, starts, answers = z["ids"], z["starts"], z["answers"].reshape(-1, 3)
        id_off, start_off, ans_off = z["id_off"], z["start_off"], z["ans_off"]
    except Exception:
        return None
    if len(id_off) != n + 1 or len(start_off) != n + 1 or len(ans_off) != n + 1 \
            or id_off[0] != 0 or id_off[-1] != len(ids) or start_off[-1] != len(starts) \
            or ans_off[-1] != len(answers) \
            or (np.diff(id_off) < 0).any() or (np.diff(start_off) < 0).any() or (np.diff(ans_off) < 0).any():
        return None
    return [(ids[id_off[i]:id_off[i + 1]].tolist(), starts[start_off[i]:start_off[i + 1]].tolist(),
             [tuple(int(v) for v in a) for a in answers[ans_off[i]:ans_off[i + 1]]]) for i in range(n)]


def _save_cached(path: Path, found: list[Record]) -> None:
    def packed(field: str, dtype) -> tuple[np.ndarray, np.ndarray]:
        parts = [np.asarray(getattr(r, field), dtype=dtype) for r in found]
        lens = np.array([len(p) for p in parts], dtype=np.int64)
        return (np.concatenate(parts) if parts else np.zeros(0, dtype=dtype),
                np.concatenate([[0], np.cumsum(lens)]))

    try:
        ids, id_off = packed("ids", np.int32)
        starts, start_off = packed("starts", np.int32)
        flat = [a for r in found for a in r.answers]
        ans_off = np.concatenate([[0], np.cumsum([len(r.answers) for r in found])])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, ids=ids, starts=starts, id_off=id_off, start_off=start_off,
                 answers=np.asarray(flat, dtype=np.int32).reshape(-1, 3), ans_off=ans_off)
    except Exception:
        pass                       # a cache that cannot be written must not stop a run


def encode(tok: Tokenizer, lang: str, split: str, types: dict[str, str] | None = None) -> list[Record]:
    texts = records(lang, split)
    path = _cache_path(tok, lang, split, texts)
    cached = _load_cached(path, len(texts))
    if cached is not None:
        found = []
        for i, (text, (ids, starts, answers)) in enumerate(zip(texts, cached)):
            rec = Record(lang, split, i, text, ids, starts,
                         (types or {}).get(text.strip(NL), ""))
            rec.answers = answers
            found.append(rec)
        return found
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
    _save_cached(path, found)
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


def _assign_rows(sizes: np.ndarray, order: list[int], context: int) -> tuple[np.ndarray, int]:
    """The row of each record in `order`: records fill one sequence after
    another in the shuffled order, and a record that does not fit starts
    the next sequence. A row starts with the opening <|endoftext|>, so
    its records have `context - 1` places. Returns (row per shuffled
    record, row count)."""
    capacity = context - 1
    row_of = np.empty(len(order), dtype=np.int64)
    row, left = 0, capacity
    for pos, i in enumerate(order):
        seg = int(sizes[i])
        if seg > capacity:
            raise ValueError(f"a record of {seg} tokens fits no sequence of {context}")
        if seg > left:
            row += 1
            left = capacity
        row_of[pos] = row
        left -= seg
    return row_of, row + 1 if len(order) else 0


def packed_count(recs: list[Record], context: int, seed: int, epoch: int) -> int:
    """How many sequences `packed` makes for this epoch, from record
    sizes alone: counting steps used to pack every epoch once over."""
    if not recs:
        return 1
    order = list(range(len(recs)))
    random.Random(f"{seed}:{epoch}").shuffle(order)
    _, n_rows = _assign_rows(np.array([r.size for r in recs], dtype=np.int64), order, context)
    return n_rows


def packed(recs: list[Record], context: int, eos: int, seed: int, epoch: int) -> tuple[torch.Tensor, float]:
    """One epoch's sequences: (n, context) token ids, -1 where padded; and
    the share of positions that hold tokens."""
    if not recs:
        seqs = torch.full((1, context), -1, dtype=torch.int32)
        seqs[0, 0] = eos
        return seqs, 1.0 / context
    sizes = np.array([r.size for r in recs], dtype=np.int64)
    order = list(range(len(recs)))
    random.Random(f"{seed}:{epoch}").shuffle(order)
    row_of, n_rows = _assign_rows(sizes, order, context)
    total = int(sizes.sum())
    # every record's tokens followed by <|endoftext|>, in file order
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    all_tokens = np.full(total, eos, dtype=np.int32)
    for i, r in enumerate(recs):
        if r.ids:
            all_tokens[offsets[i]:offsets[i] + len(r.ids)] = r.ids
    # the same segments in row order (records of a row keep their shuffled order)
    by_row = np.argsort(row_of, kind="stable")
    seg_lens = sizes[order][by_row]
    seg_starts = np.cumsum(seg_lens) - seg_lens
    within = np.arange(total, dtype=np.int64) - np.repeat(seg_starts, seg_lens)
    src = np.repeat(offsets[np.asarray(order, dtype=np.int64)[by_row]], seg_lens) + within
    tokens = all_tokens[src]
    # place each row's tokens behind its opening <|endoftext|>
    row_total = np.zeros(n_rows, dtype=np.int64)
    np.add.at(row_total, row_of, sizes[order])
    row_starts = np.cumsum(row_total) - row_total
    within_row = np.arange(total, dtype=np.int64) - np.repeat(row_starts, row_total)
    dest = np.repeat(np.arange(n_rows, dtype=np.int64) * context, row_total) + 1 + within_row
    out = np.full(n_rows * context, -1, dtype=np.int32)
    out[dest] = tokens
    out[np.arange(n_rows, dtype=np.int64) * context] = eos
    return torch.from_numpy(out.reshape(n_rows, context)), float((total + n_rows) / (n_rows * context))


def fitting(recs: list[Record], context: int) -> list[Record]:
    """The records that fit a sequence with their separators."""
    return [r for r in recs if r.size + 1 <= context]
