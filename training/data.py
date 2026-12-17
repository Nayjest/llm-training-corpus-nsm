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

A training epoch may also read each record in another layout, drawn per
record from the layouts a config gives (by a hash of the record, the
seed and the epoch): as chat messages in the template (`chat`), as the
corpus's own text (`corpus`, the default every run so far used), or as
its text alone with no questions (`plain`). Only `corpus` is what
evaluation reads; the others teach the same content under other
wrappers. In the chat layout an answer is an assistant turn including
its closing `<|end|>`, and the template's special tokens are a third
category, `format`, counted in no character total (`variant_categories`).
"""

from __future__ import annotations

import hashlib
import random
from array import array
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from nsm.chat import messages_of, system_lines_for
from training.common import CHECKPOINTS, END, EOS, ROLE_TOKENS, SPECIALS, dataset_file, records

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
    cache: dict = field(default_factory=dict, repr=False)
    # layout → (ids as array, answers) of `variant`, filled as layouts are read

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


def categories(rec: Record, answers=None, size: int | None = None) -> np.ndarray:
    """1 where a target is part of an answer, 0 where it is text: one per
    token and one for the closing <|endoftext|>."""
    cat = np.zeros(rec.size if size is None else size + 1, dtype=np.int8)
    for first, last, _ in (rec.answers if answers is None else answers):
        cat[first:min(last, len(cat))] = 1
    return cat


def plain_of(text: str) -> str:
    """A record's text alone: its lines that are neither questions nor
    answers; a record of only those (an arithmetic sum) keeps its first
    question's words as plain text."""
    lines = [l for l in text.split("\n") if not l.startswith(("> ", "< "))]
    if lines:
        return "\n".join(lines)
    messages = messages_of(text) or []
    user = [m["content"] for m in messages if m["role"] == "user"]
    return user[0] if user else text


def chat_layout_text(messages: list[dict]) -> tuple[str, list[tuple[int, int]]]:
    """Messages in the chat template, and the character span of each
    assistant turn including its `<|end|>` — exactly the text
    `common.CHAT_TEMPLATE` renders, without needing transformers here."""
    parts, spans, at = [], [], 0
    for m in messages:
        head = f"{ROLE_TOKENS[m['role']]}\n"
        parts.append(head)
        at += len(head)
        start = at
        parts.append(m["content"])
        at += len(m["content"])
        if m["role"] == "assistant":
            spans.append((start, at + len(END)))
        parts.append(f"{END}\n")
        at += len(END) + 1
    return "".join(parts), spans


def chat_prompt(messages: list[dict]) -> str:
    """Messages in the template, ending where the assistant's turn begins."""
    return chat_layout_text(messages)[0] + f"{ROLE_TOKENS['assistant']}\n"


def variant(rec: Record, tok: Tokenizer, layout: str):
    """(ids, answers) of a record read in `layout`: `corpus` is the record
    itself, `plain` its text alone, `chat` its messages in the template
    (falling back to `corpus` where the record has no answer, or the
    tokenizer has no template tokens). Encoded once and kept."""
    if layout not in rec.cache:
        if layout == "plain":
            ids = tok.encode(plain_of(rec.text), add_special_tokens=False).ids
            rec.cache[layout] = (array("I", ids), [])
        elif layout == "chat" and tok.token_to_id(ROLE_TOKENS["user"]) is not None:
            messages = messages_of(rec.text, system_lines_for(rec.lang))
            if messages is None:
                rec.cache[layout] = rec.cache["corpus"] = (array("I", rec.ids), rec.answers)
            else:
                text, spans = chat_layout_text(messages)
                enc = tok.encode(text, add_special_tokens=False)
                answers = []
                for turn, (start, end) in enumerate(spans):
                    toks = [k for k, (s, e) in enumerate(enc.offsets) if e > start and s < end]
                    if toks:
                        answers.append((toks[0], toks[-1] + 1, turn))
                rec.cache[layout] = (array("I", enc.ids), answers)
        else:
            rec.cache[layout] = (array("I", rec.ids), rec.answers)
    ids, answers = rec.cache[layout]
    return list(ids), answers


def variant_categories(rec: Record, tok: Tokenizer, layout: str) -> np.ndarray:
    """A variant's categories: 1 for its answers, 2 for the template's
    special tokens that are not part of one, 0 for its text."""
    ids, answers = variant(rec, tok, layout)
    cat = categories(rec, answers, len(ids))
    if layout == "chat":
        special = {tok.token_to_id(t) for t in SPECIALS}
        special.discard(None)
        for i, token in enumerate(ids):
            if token in special and not cat[i]:
                cat[i] = 2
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
    found = [answered(Record(lang, split, i, text, enc.ids, [s for s, _ in enc.offsets],
                             (types or {}).get(text.strip(NL), "")))
             for i, (text, enc) in enumerate(zip(texts, encoded))]
    _save_cached(path, found)
    return found


def answered(rec: Record) -> Record:
    """The record with its answers: (first token, last token + 1, line
    number) of each answer line."""
    lines = lines_of(rec.text)
    for number, (start, end, is_answer) in enumerate(lines):
        if not is_answer:
            continue
        first = next(k for k, s in enumerate(rec.starts) if s > start)
        last = next((k for k, s in enumerate(rec.starts) if s > end), len(rec.ids))
        if last == len(rec.ids) and number == len(lines) - 1:
            last += 1                  # the closing <|endoftext|>
        rec.answers.append((first, last, number))
    return rec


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


LAYOUTS = ("chat", "corpus", "plain")


def layout_of(rec: Record, seed: int, epoch: int, layouts: dict[str, float]) -> str:
    """The layout one record is read in this epoch: drawn from a hash of
    the record, the seed and the epoch, by the config's shares."""
    total = sum(layouts.get(name, 0.0) for name in LAYOUTS)
    at = random.Random(f"layout:{seed}:{epoch}:{rec.lang}/{rec.split}/{rec.index}").random() * total
    for name in LAYOUTS:
        at -= layouts.get(name, 0.0)
        if at < 0:
            return name
    return "corpus"


def _epoch_view(recs: list[Record], context: int, seed: int, epoch: int,
                tok: Tokenizer | None, layouts: dict[str, float] | None):
    """One epoch's (ids, answers, sizes) per record, in the layout drawn
    for it, and the shuffled order of the records that fit this layout."""
    if layouts and tok is not None:
        chosen = [variant(r, tok, layout_of(r, seed, epoch, layouts)) for r in recs]
    else:
        chosen = [(r.ids, r.answers) for r in recs]
    sizes = np.array([len(ids) + 1 for ids, _ in chosen], dtype=np.int64)
    order = list(range(len(recs)))
    random.Random(f"{seed}:{epoch}").shuffle(order)
    fits = [i for i in order if sizes[i] <= context - 1]
    return chosen, sizes, fits


def packed_count(recs: list[Record], context: int, seed: int, epoch: int,
                 tok: Tokenizer | None = None, layouts: dict[str, float] | None = None) -> int:
    """How many sequences `packed` makes for this epoch, from record
    sizes alone: counting steps used to pack every epoch once over."""
    if not recs:
        return 1
    _, sizes, fits = _epoch_view(recs, context, seed, epoch, tok, layouts)
    if not fits:
        return 1
    _, n_rows = _assign_rows(sizes, fits, context)
    return max(1, n_rows)


def packed(recs: list[Record], context: int, eos: int, seed: int, epoch: int,
           tok: Tokenizer | None = None, layouts: dict[str, float] | None = None,
           answer_only: bool = False):
    """One epoch's sequences: (n, context) token ids, -1 where padded; and
    the share of positions that hold tokens. With `layouts`, each record
    is read in the layout `layout_of` draws for it (a record too long in
    that layout is left out this epoch); with `answer_only`, also the
    mask of positions that are part of an answer — the chat phase's loss."""
    if not recs:
        seqs = torch.full((1, context), -1, dtype=torch.int32)
        seqs[0, 0] = eos
        fill = 1.0 / context
        if answer_only:
            return seqs, fill, torch.zeros((1, context), dtype=torch.int32)
        return seqs, fill
    chosen, sizes, order = _epoch_view(recs, context, seed, epoch, tok, layouts)
    if not order:
        seqs = torch.full((1, context), -1, dtype=torch.int32)
        seqs[0, 0] = eos
        fill = 1.0 / context
        if answer_only:
            return seqs, fill, torch.zeros((1, context), dtype=torch.int32)
        return seqs, fill
    row_of, n_rows = _assign_rows(sizes, order, context)
    total = int(sizes[order].sum())
    # every record's tokens followed by <|endoftext|>, in file order
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    all_tokens = np.full(int(sizes.sum()), eos, dtype=np.int32)
    for i, (ids, _) in enumerate(chosen):
        if ids:
            all_tokens[offsets[i]:offsets[i] + len(ids)] = ids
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
    fill = float((total + n_rows) / (n_rows * context))
    seqs = torch.from_numpy(out.reshape(n_rows, context))
    if not answer_only:
        return seqs, fill
    mask = np.zeros(n_rows * context, dtype=np.int32)
    for pos in range(len(order)):
        for first, last, _ in chosen[order[by_row[pos]]][1]:
            lo, hi = int(seg_starts[pos]) + first, int(seg_starts[pos]) + min(last, int(seg_lens[pos]))
            if hi > lo:
                mask[dest[lo:hi]] = 1
    return seqs, fill, torch.from_numpy(mask.reshape(n_rows, context))


def fitting(recs: list[Record], context: int) -> list[Record]:
    """The records that fit a sequence with their separators."""
    return [r for r in recs if r.size + 1 <= context]


def mixed(recs: list[Record], weights: dict[str, int]) -> list[Record]:
    """The records one epoch reads: each as many times as its type's
    weight (a config's `[data] weights`); a type not named is read once,
    and a weight of 0 leaves the type out."""
    return [r for r in recs for _ in range(weights.get(r.type, 1))]


def first_passes(recs: list[Record], first: dict[str, int]) -> list[list[Record]]:
    """The records read before the first epoch (a config's `[data] first`),
    pass by pass: pass p holds every record whose type is given more than
    p passes. Pass p is packed as epoch -1 - p, so its order is its own."""
    return [[r for r in recs if first.get(r.type, 0) > p]
            for p in range(max(first.values(), default=0))]
