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

With `[books]`, BookSchedule plans the whole run before counting steps.
The same NSM rows, layouts and weights are available for replay. A book
chunk always has its own row, with neither a chat wrapper nor a neighbour;
with `[books] question_share`, a share of those rows instead holds an excerpt
of the chunk and questions it answers (`book_questions`), in the chat or
the corpus layout. With `min_passes`, the mixed schedule inserts any
missing full reads without displacing more NSM rows.

A config's `[skills]` adds the skill stream (`SkillStream`, at the end
of this file): records of the symbolic skills, drawn fresh by their
generators while training, packed into rows of their own and spread
through each epoch at a share of its rows, or sized by records per
skill and laid out over the run by a profile (`Plan`). A record whose
problem is held out (`is_test`) never enters training; held-out records
test each skill (`SkillStream.tests`, scored by `evaluate.skills`).

Each token of a record is either `text` or `answer`: an answer is a line
"< …" after its "<", and the line break or the end of the record that
closes it; an answer of several lines is a fenced block from its "< ```"
line through its closing fence (`nsm.chat.answer_spans`), and the line
break or end after the fence. The plain layout leaves such a block out
with the other answers. Bits per character are counted for both and in all, and an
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

import dataclasses
import hashlib
import json
import random
import re
import threading
import zlib
from array import array
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from nsm.chat import answer_spans, messages_of, system_lines_for
from training.common import CHECKPOINTS, END, EOS, ROLE_TOKENS, SPECIALS, book_min_passes, dataset_file, records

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
    level: float = 0           # release layer, including the basic frames at 0.5
    reads: int = 1             # times an epoch reads it: a fresh pool's share (`pool.spread`)

    @property
    def size(self) -> int:
        return len(self.ids) + 1      # with the <|endoftext|> after it


@dataclass
class Chunk:
    lang: str
    book: str
    key: str
    ids: array
    unseen: float
    digest: str
    sampling_group: str = ""
    part: int = 0             # the section of its document (`books.sections`)
    pieces: tuple = ()        # the sizes of the passages it joins (`books.joined`), or of its short rows

    @property
    def size(self) -> int:
        return len(self.ids) + 1


@dataclass
class Long(Chunk):
    """Records of the corpus too long for a row of the context, read together in one
    row of `[books] context` where a book passage would be (`[books] records`). Each
    record is followed by `<|endoftext|>`, as in a row of the context, so `ids` holds the
    separators between them; `pieces` is each record's size with its separator, `kinds`
    its type and `answers` its answer tokens, for the coverage count."""
    kinds: tuple = ()
    answers: tuple = ()


def passages(chunks) -> list[Chunk]:
    """The book passages of placed chunks: every chunk but the corpus's long records."""
    return [c for c in chunks if not isinstance(c, Long)]


def difficulty(unit: Record | Chunk, highest: float = 0) -> float:
    """Keep fractional NSM layers. The next interval belongs to book text."""
    return unit.level if isinstance(unit, Record) else highest + 1 + unit.unseen


def lines_of(text: str) -> list[tuple[int, int, bool]]:
    """(start, end, opens an answer) of each line; `end` is its line break,
    or the end of the text. The other lines of an answer's block are not
    marked: `answer_blocks` gives each answer whole."""
    found, at = [], 0
    for line in text.split("\n"):
        found.append((at, at + len(line), line.startswith("< ")))
        at += len(line) + 1
    return found


def answer_blocks(text: str) -> list[tuple[int, int, int]]:
    """(start, end, line number) of each answer: its `< ` line, or its block
    through the closing fence; `end` is the last line's line break, or the
    end of the text, and the line number is the answer's first."""
    lines = lines_of(text)
    return [(lines[a][0], lines[b - 1][1], a) for a, b in answer_spans(text.split("\n"))]


def categories(rec: Record, answers=None, size: int | None = None) -> np.ndarray:
    """1 where a target is part of an answer, 0 where it is text: one per
    token and one for the closing <|endoftext|>."""
    cat = np.zeros(rec.size if size is None else size + 1, dtype=np.int8)
    for first, last, _ in (rec.answers if answers is None else answers):
        cat[first:min(last, len(cat))] = 1
    return cat


def plain_of(text: str) -> str:
    """A record's text alone: its lines that are neither questions nor
    answers (an answer's block left out whole); a record of only those (an
    arithmetic sum) keeps its first question's words as plain text."""
    lines = text.split("\n")
    inside = {n for a, b in answer_spans(lines) for n in range(a, b)}
    lines = [l for n, l in enumerate(lines) if n not in inside and not l.startswith("> ")]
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


def encode_variants(recs: list[Record], tok: Tokenizer, layouts: list[str]) -> None:
    """Each record's variant in its layout (`variant`), encoded in one batch
    for the records that do not have it yet: the same ids and answers as
    `variant` gives one by one, many times faster on a large train split."""
    chat = tok.token_to_id(ROLE_TOKENS["user"]) is not None
    todo: dict[str, list] = {"plain": [], "chat": []}
    for rec, layout in zip(recs, layouts):
        if layout in rec.cache or layout not in todo:
            continue
        if layout == "plain":
            todo["plain"].append((rec, plain_of(rec.text), None))
        elif chat:
            messages = messages_of(rec.text, system_lines_for(rec.lang))
            if messages is None:
                rec.cache["chat"] = rec.cache["corpus"] = (array("I", rec.ids), rec.answers)
            else:
                todo["chat"].append((rec, *chat_layout_text(messages)))
    for layout, items in todo.items():
        seen: set[int] = set()
        items = [it for it in items if id(it[0]) not in seen and not seen.add(id(it[0]))]
        for start in range(0, len(items), 8192):
            part = items[start:start + 8192]
            for (rec, text, spans), enc in zip(part, tok.encode_batch([t for _, t, _ in part],
                                                                      add_special_tokens=False)):
                if layout == "plain":
                    rec.cache["plain"] = (array("I", enc.ids), [])
                    continue
                answers = []
                for turn, (lo, hi) in enumerate(spans):
                    toks = [k for k, (a, b) in enumerate(enc.offsets) if b > lo and a < hi]
                    if toks:
                        answers.append((toks[0], toks[-1] + 1, turn))
                rec.cache["chat"] = (array("I", enc.ids), answers)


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
    for start, end, _ in answer_blocks(rec.text):
        answer += end - start              # after "<": " …" and its line break or end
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


def encode(tok: Tokenizer, lang: str, split: str, types: dict[str, str] | None = None,
           texts: list[str] | None = None) -> list[Record]:
    """A split's records, tokenized: the release's, or the given `texts` (a pool's)."""
    texts = records(lang, split) if texts is None else texts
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
    number) of each answer line, or of each answer's block (`answer_blocks`)."""
    for start, end, number in answer_blocks(rec.text):
        first = next(k for k, s in enumerate(rec.starts) if s > start)
        last = next((k for k, s in enumerate(rec.starts) if s > end), len(rec.ids))
        if last == len(rec.ids) and end == len(rec.text):
            last += 1                  # the closing <|endoftext|>
        rec.answers.append((first, last, number))
    return rec


def types(lang: str, version: str | None = None, *, levels: dict | None = None,
          train_counts: Counter | None = None) -> dict[str, str]:
    """The type of each record, by its text, from records.yaml. Line breaks
    around a text are left out: in datasets 0.1.0, 342 Ukrainian `defrule`
    records end with one, so the .txt file splits it off to the next record."""
    from nsm.core import yamlio
    rows = yamlio.loads(dataset_file(lang, "records.yaml", version))
    if train_counts is not None:
        train_counts.update(row["type"] for row in rows if row["split"] == "train")
    if levels is not None:
        levels.update((row["text"].strip(NL), float(row["layer"])) for row in rows if row["split"] == "train")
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
            # Plain keeps only the question of an access record. A single
            # exposure must teach its answer too. Charge the actual layout.
            if name == "plain" and rec.split == "access":
                return "chat" if layouts.get("chat") and not layouts.get("corpus") else "corpus"
            return name
    return "corpus"


def _epoch_view(recs: list[Record], context: int, seed: int, epoch: int,
                tok: Tokenizer | None, layouts: dict[str, float] | None, level_prefix: float = 0,
                *, longest: int = 0):
    """One epoch's (ids, answers, sizes) per record, in the layout drawn
    for it, and the shuffled order of the records that fit this layout.
    With `longest`, also the records too long for a row of the context
    that fit a row of `longest`, in the same shuffled order."""
    if layouts and tok is not None:
        drawn = [layout_of(r, seed, epoch, layouts) for r in recs]
        encode_variants(recs, tok, drawn)
        chosen = [variant(r, tok, layout) for r, layout in zip(recs, drawn)]
    else:
        chosen = [(r.ids, r.answers) for r in recs]
    sizes = np.array([len(ids) + 1 for ids, _ in chosen], dtype=np.int64)
    order = list(range(len(recs)))
    random.Random(f"{seed}:{epoch}").shuffle(order)
    fits = [i for i in order if sizes[i] <= context - 1]
    if level_prefix:
        n = round(len(fits) * level_prefix)
        fits[:n] = sorted(fits[:n], key=lambda i: difficulty(recs[i]))  # ties stay shuffled
    if longest:
        return chosen, sizes, fits, [i for i in order if context - 1 < sizes[i] <= longest - 1]
    return chosen, sizes, fits


def long_units(recs: list[Record], chosen, sizes, at: list[int], capacity: int, eos: int,
               epoch: int) -> list[Long]:
    """The records `at` (their variants `chosen`, sizes with the separator), in order, in
    rows of `capacity` tokens: a record starts the next row when it does not fit, as in
    `_assign_rows`."""
    out, run = [], []

    def close() -> None:
        if not run:
            return
        ids = array("I")
        for j, i in enumerate(run):
            if j:
                ids.append(eos)
            ids.extend(chosen[i][0])
        out.append(Long(recs[run[0]].lang, "", f"nsm:{epoch}:{len(out)}", ids, 0.0,
                        hashlib.sha256(ids.tobytes()).hexdigest(),
                        pieces=tuple(int(sizes[i]) for i in run),
                        kinds=tuple(recs[i].type for i in run),
                        answers=tuple(sum(b - a for a, b, _ in chosen[i][1]) for i in run)))

    left = capacity - 1
    for i in at:
        if sizes[i] > left:
            close()
            run, left = [], capacity - 1
        run.append(i)
        left -= int(sizes[i])
    close()
    return out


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


def rows_of(recs: list[Record], context: int, seed: int, epoch,
            tok: Tokenizer | None = None, layouts: dict[str, float] | None = None) -> np.ndarray:
    """The row `packed` puts each record in, with the same arguments; -1 for
    a record it leaves out."""
    _, sizes, order = _epoch_view(recs, context, seed, epoch, tok, layouts)
    row = np.full(len(recs), -1, dtype=np.int64)
    if order:
        row[np.asarray(order, dtype=np.int64)] = _assign_rows(sizes, order, context)[0]
    return row


def packed(recs: list[Record], context: int, eos: int, seed: int, epoch: int,
           tok: Tokenizer | None = None, layouts: dict[str, float] | None = None,
           answer_only: bool = False, *, level_prefix: float = 0, trace=None):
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
    chosen, sizes, order = _epoch_view(recs, context, seed, epoch, tok, layouts, level_prefix)
    if not order:
        seqs = torch.full((1, context), -1, dtype=torch.int32)
        seqs[0, 0] = eos
        fill = 1.0 / context
        if answer_only:
            return seqs, fill, torch.zeros((1, context), dtype=torch.int32)
        return seqs, fill
    row_of, n_rows = _assign_rows(sizes, order, context)
    if trace is not None:
        trace.packed(recs, chosen, sizes, order, row_of.copy(), answer_only)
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


def training_sources(recs: list[Record], live_dialogue: bool) -> list[Record]:
    """Keep one source per family for main, prefix and chat replay.

    Standard runs draw contrast in padding. Controlled runs either draw
    their own mix or disable it altogether. Only the dedicated dialogue
    experiment supplies its own multi-turn records. Evaluation and
    standalone consumers keep the published samples.
    """
    return [r for r in recs if r.type != "contrast" and not (live_dialogue and r.type == "dialogue")]


def fitting(recs: list[Record], context: int) -> list[Record]:
    """The records that fit a sequence with their separators."""
    return [r for r in recs if r.size + 1 <= context]


def mixed(recs: list[Record], weights: dict[str, int]) -> list[Record]:
    """The records one epoch reads: each as many times as its type's
    weight (a config's `[data] weights`) times its own reads (a fresh
    pool's, `pool.spread`); a type not named is read once, and a weight
    of 0 leaves the type out."""
    return [r for r in recs for _ in range(weights.get(r.type, 1) * r.reads)]


def first_passes(recs: list[Record], first: dict[str, int]) -> list[list[Record]]:
    """The records read before the first epoch (a config's `[data] first`),
    pass by pass: pass p holds every record whose type is given more than
    p passes. Pass p is packed as epoch -1 - p, so its order is its own."""
    return [[r for r in recs if first.get(r.type, 0) > p]
            for p in range(max(first.values(), default=0))]


BOOK_SCHEDULES = ("ordered", "staged", "mixed", "books_first", "none", "levels")


def book_draws(chunks: list[Chunk], budget: int, seed: int,
               max_passes: int = 2, max_work_share: float = 1.0, *, allow_empty: bool = False) -> list[Chunk]:
    """Share a feasible budget across languages, capping all editions of a work together."""
    if type(max_passes) is not int or max_passes < 1 or not 0 < max_work_share <= 1:
        raise ValueError("invalid book repetition or work limit")
    if not budget:
        return []
    pools, supply = {}, {}
    for c in chunks:
        pools.setdefault(c.lang, []).append(c)
        amounts = supply.setdefault(c.lang, {})
        group = c.sampling_group or c.book
        amounts[group] = amounts.get(group, 0) + max_passes * c.size
    if not pools:
        raise ValueError("empty book pool")
    # Reduce every language's quota to the capacity of the scarcest one.
    # Work budgets are continuous here. Whole chunks are indivisible below.
    quota = budget // len(pools)
    # Leave room for incomplete final chunks in the per-work quotas.
    # A smoke budget still needs to fit one whole passage per group.
    if max_work_share < 1 and all(len(m) * max_work_share * 0.98 >= 1 for m in supply.values()):
        max_work_share *= 0.98
    for lang, amounts in supply.items():
        if len(amounts) * max_work_share < 1 - 1e-10:
            if allow_empty:
                # No balanced mix is possible. Full passes can still supply all the prose.
                return []
            raise ValueError(f"{lang}: too few works for max_work_share")
        lo, hi = 0, quota
        while lo < hi:
            mid = (lo + hi + 1) // 2
            capacity = sum(min(n, mid * max_work_share) for n in amounts.values())
            if capacity + 1e-7 < mid:
                hi = mid - 1
            else:
                lo = mid
        quota = lo
    cap = max(max(c.size for c in chunks), int(quota * max_work_share))
    drawn = []
    for lang, pool in sorted(pools.items()):
        rng = random.Random(f"books:{seed}:{lang}")
        left, used = quota, {}
        for _ in range(max_passes):
            rng.shuffle(pool)
            for c in pool:
                group = c.sampling_group or c.book
                if c.size <= left and used.get(group, 0) + c.size <= cap:
                    drawn.append(c)
                    left -= c.size
                    used[group] = used.get(group, 0) + c.size
            if not left:
                break
    random.Random(f"books:{seed}").shuffle(drawn)
    return drawn


def sampled_books(chunks: list[Chunk], cfg: dict, budget: int, seed: int) -> list[Chunk]:
    """Same base sample for training, cost audits and evidence replay."""
    return book_draws(chunks, budget, seed, cfg.get("max_passes", 2), cfg.get("max_work_share", 1.0),
                      allow_empty=bool(book_min_passes(cfg)))


def missing_prose(chunks: list[Chunk], drawn: list[Chunk], questions: Counter,
                  minimum: int, seed: int) -> list[Chunk]:
    """Top up the sampled mix. A question replaces its source with an excerpt."""
    full = Counter(c.key for c in drawn)
    full.subtract(questions)
    extra = [c for c in chunks for _ in range(minimum - full[c.key])]
    random.Random(f"book-coverage:{seed}").shuffle(extra)
    return extra


def question_row(tok, text: str, other: str, lang: str, rng: random.Random, context: int,
                 layout: str, n: int = 3) -> tuple[array, list] | None:
    """The ids of an excerpt of `text` and its questions in `layout`,
    the excerpt cut shorter until the row fits; None when the passage
    gives no question in that language."""
    from training import book_questions
    if lang not in book_questions.wordings():
        return None
    chars = int(0.7 * len(text))
    for _ in range(6):
        made = book_questions.ask(text, lang, rng, other, chars, n=n)
        if made is None:
            return None
        text_of = book_questions.record(*made)
        if layout == "chat":
            text_of = chat_layout_text(messages_of(text_of))[0]
        ids = tok.encode(text_of, add_special_tokens=False).ids
        if len(ids) + 2 <= context:
            return array("I", ids), made[1]
        chars = int(0.75 * chars)
    return None


class BookSchedule:
    """A fixed plan of NSM rows and passages, reproducible from any epoch.

    The scale is the release layer, then max(layer) + 1 + unseen.
    Raise the bound through the first pass, then through the selected
    passages. All subsequent NSM passes are shuffled replay. Reserve the
    last tenth of NSM rows for consolidation before the usual chat phase.

    With `span` k > 1 a passage has a row k times the context (`[books]
    context`). The plan then counts in units of k rows: k consecutive NSM
    rows, or one passage in the k rows, read as one row by the trainer
    (`book_rows`). NSM rows keep their packed order and their own rows; an
    epoch's last unit is filled up with empty rows.

    With `records` (`[books] records`) the records of an epoch too long for
    a row of the context but not for one of the span are read too: in
    rows of the span of their own (`Long`), spread evenly over the epoch
    after the passages are placed. A run without it leaves them out, as
    before.
    """

    def __init__(self, recs: list[Record], chunks: list[Chunk], cfg: dict, epochs: int,
                 context: int, seed: int, tok, layouts, *, epoch_records=None, span: int = 1,
                 records: bool = False, eos: int = 0):
        if type(span) is not int or span < 1:
            raise ValueError(f"a book row spans a whole number of rows, not {span!r}")
        if records and span == 1:
            raise ValueError("records longer than the context need book rows longer than the context")
        self.span = span
        mode = cfg.get("schedule", "ordered")
        share = float(cfg.get("share", 0.3))
        if mode not in BOOK_SCHEDULES or not 0 <= share <= 0.5:
            raise ValueError(f"unknown book schedule or invalid share: {mode}, {share}")
        self.prefix = (1.0 if epochs > 1 else 0.1) if mode in ("ordered", "levels") else 0.0
        minimum = book_min_passes(cfg)
        maximum = cfg.get("max_passes", 2)
        self.fixed = cfg.get("fixed_rows", False)
        self.rows, row_targets = [], []
        replaceable = []
        targets = 0
        longs = []
        for e in range(epochs):
            current = epoch_records(e) if epoch_records else recs
            view = _epoch_view(current, context, seed, e, tok, layouts, self.prefix if e == 0 else 0,
                               longest=span * context if records else 0)
            chosen, sizes, order = view[:3]
            if records:
                longs.append(long_units(current, chosen, sizes, view[3], span * context, eos, e))
            if not order:
                raise ValueError("books require fitting NSM records for replay")
            targets += int(sizes[order].sum())
            indices, count = _assign_rows(sizes, order, context)
            units = -(-count // span)
            self.rows.append(units)
            if self.fixed:
                row_targets.append(np.bincount(indices // span, weights=sizes[order],
                                               minlength=units).astype(np.int64))
                if epoch_records:
                    keep = np.ones(units, dtype=bool)
                    for j, i in enumerate(order):
                        if current[i].split == "access":
                            keep[indices[j] // span] = False
                    replaceable.append(keep)

        budget = 0 if mode in ("none", "levels") else int(targets * share / (1 if self.fixed else 1 - share))
        drawn = sampled_books(chunks, cfg, budget, seed)
        if mode == "ordered":
            highest = max(r.level for r in recs)
            # A rising bound in five-point bands keeps repeated draws of a
            # small language shuffled rather than next to one another.
            drawn.sort(key=lambda c: int(20 * difficulty(c, highest)))
        amounts = {}
        for c in drawn:
            amounts[c.lang] = amounts.get(c.lang, 0) + c.size
        if budget and not minimum and (not drawn or set(amounts) != {c.lang for c in chunks}):
            raise ValueError("book share too small to draw a chunk per language")
        total = sum(amounts.values())
        self.meta = {"schedule": mode, "nsm_targets": targets, "book_targets": amounts,
                     "share": total / (total + targets), "draws": len(drawn),
                     "unique": len({c.key for c in drawn})}

        # A slot is a row of the combined stream. Keep NSM in its packed order.
        n = sum(self.rows)
        warm = tail = 0
        if mode in ("ordered", "staged"):
            warm = self.rows[0] if epochs > 1 else round(0.1 * n)
            tail = min(n - warm, max(1, round(0.1 * n)))
        self.places = [[] for _ in self.rows]
        self.chunks = [[] for _ in self.rows]
        # Spread passages over the available NSM rows, keeping even a small
        # replay share present throughout the middle of the curriculum.
        slots = None
        available = n - warm - tail
        if replaceable:
            slots = np.flatnonzero(np.concatenate(replaceable)[warm:n - tail]) + warm
            available = len(slots)
        if self.fixed and len(drawn) > available:
            raise ValueError("not enough replaceable NSM rows for this book schedule")
        e, base = 0, 0
        for i, c in enumerate(drawn):
            if mode == "books_first":
                before = i if self.fixed else 0
            else:
                before = warm + (2 * i + 1) * available // (2 * len(drawn))
            if slots is not None:
                before = int(slots[before - warm])
            while before >= base + self.rows[e]:
                base += self.rows[e]
                e += 1
            self.places[e].append(before - base + (0 if self.fixed else len(self.chunks[e])))
            self.chunks[e].append(c)
        asked = float(cfg.get("question_share", 0))
        if not 0 <= asked <= 1:
            raise ValueError("question_share is a share of the book rows, from 0 to 1")
        if asked and drawn and minimum < maximum:
            self.meta.update(self.ask(asked, chunks, seed, context, tok, layouts,
                                      int(cfg.get("questions_per_row", 3)), maximum - minimum))
            # A question row can be shorter than its source. Report what
            # was packed while keeping the original draw and its position.
            amounts = dict.fromkeys(amounts, 0)
            for epoch in self.chunks:
                for c in epoch:
                    amounts[c.lang] += c.size
            total = sum(amounts.values())
            self.meta.update(book_targets=amounts, share=total / (targets + total))
        # Keep the original replacement mask even when extra prose shifts the book rows.
        self.replaced = self.places if self.fixed else [[] for _ in self.rows]
        if self.fixed:
            # The sampled mix replaces complete rows. Any full-pass additions come after this accounting.
            removed = sum(int(t[p].sum()) for t, p in zip(row_targets, self.places))
            targets -= removed
            self.meta.update(replaced_targets=removed, nsm_targets=targets, share=total / (targets + total))
        if minimum:
            questions = Counter(c.key[:-1] for epoch in self.chunks for c in epoch if c.key.endswith("?"))
            extra = missing_prose(chunks, drawn, questions, minimum, seed)
            if extra:
                self.insert_prose(extra)
            full = Counter(c.key for epoch in self.chunks for c in epoch if not c.key.endswith("?"))
            if not chunks or len(full) != len(chunks) or any(
                    full[c.key] < minimum or full[c.key] + questions[c.key] > maximum for c in chunks):
                raise ValueError("incomplete book coverage or too many reads of a passage")
            for c in extra:
                amounts[c.lang] = amounts.get(c.lang, 0) + c.size
            total = sum(amounts.values())
            self.meta.update(draws=len(drawn) + len(extra), unique=len(full), share=total / (targets + total),
                             extra_prose_rows=len(extra), full_passes=min(full.values()))
        if records:
            self.insert_long(longs)
            self.meta["long_records"] = {
                "records": sum(len(c.pieces) for epoch in longs for c in epoch),
                "rows": sum(len(epoch) for epoch in longs),
                "targets": sum(c.size for epoch in longs for c in epoch)}

    def insert_long(self, longs: list[list[Long]]) -> None:
        """Each epoch's long records among its units, spread evenly, as `insert_prose`
        spreads passages over the run; every other unit keeps its order."""
        self.places = list(self.places)         # `replaced` may be the same list
        for e, extra in enumerate(longs):
            if not extra:
                continue
            size = self.units(e)
            slots = [(2 * i + 1) * size // (2 * len(extra)) for i in range(len(extra))]
            existing = [(p + bisect_right(slots, p), c) for p, c in zip(self.places[e], self.chunks[e], strict=True)]
            added = [(p + j, c) for j, (p, c) in enumerate(zip(slots, extra, strict=True))]
            merged = sorted(existing + added, key=lambda pair: pair[0])
            self.places[e] = [p for p, _ in merged]
            self.chunks[e] = [c for _, c in merged]

    def insert_prose(self, extra: list[Chunk]) -> None:
        """Insert complete passages evenly across the existing stream, preserving every base row."""
        sizes = [self.units(e) for e in range(len(self.rows))]
        total = sum(sizes)
        before = [(2 * i + 1) * total // (2 * len(extra)) for i in range(len(extra))]
        original = self.places
        self.places = []
        start = first = 0
        for e, size in enumerate(sizes):
            end = bisect_right(before, start + size - 1)
            slots = [p - start for p in before[first:end]]
            existing = [(p + bisect_right(slots, p), c) for p, c in zip(original[e], self.chunks[e], strict=True)]
            added = [(p + j, extra[first + j]) for j, p in enumerate(slots)]
            merged = sorted(existing + added, key=lambda pair: pair[0])
            self.places.append([p for p, _ in merged])
            self.chunks[e] = [c for _, c in merged]
            start += size
            first = end

    def ask(self, share: float, pool: list[Chunk], seed: int, context: int, tok, layouts, n: int,
            question_limit: int) -> dict:
        """Read a share of the placed passages as an excerpt and questions
        that it answers (`book_questions`), in the chat or the corpus
        layout by the config's shares of the two. The row keeps its place,
        so a control and this run still read the same NSM rows. A long
        passage (`span` > 1) is asked in rows of the context, one for each
        passage it joins, as the passages of a run without long rows are:
        only prose is read in long rows."""
        if tok is None:
            raise ValueError("book questions need the tokenizer")
        weights = {k: (layouts or {}).get(k, 0.0) for k in ("chat", "corpus")}
        if tok.token_to_id(ROLE_TOKENS["user"]) is None or not sum(weights.values()):
            weights = {"corpus": 1.0}
        by_lang: dict[str, list[Chunk]] = {}
        for c in pool:
            by_lang.setdefault(c.lang, []).append(c)
        rows = targets = 0
        forms: dict[str, int] = {}
        read: dict[str, int] = {}
        converted = Counter()
        for e, epoch in enumerate(self.chunks):
            for j, c in enumerate(epoch):
                if converted[c.key] >= question_limit:
                    continue
                rng = random.Random(f"questions:{seed}:{e}:{j}:{c.key}")
                if rng.random() >= share:
                    continue
                at, layout = rng.random() * sum(weights.values()), "corpus"
                for name, weight in weights.items():
                    at -= weight
                    if at < 0:
                        layout = name
                        break
                other = rng.choice(by_lang[c.lang])
                if self.span > 1:
                    made = self._asked_rows(tok, c, other, rng, context, layout, n)
                    if made is None:
                        continue
                    ids, asked, pieces, questions = made
                    epoch[j] = dataclasses.replace(c, ids=ids, key=f"{c.key}?", pieces=pieces)
                    converted[c.key] += 1
                    rows += questions
                    targets += len(ids) + len(pieces)
                    read[layout] = read.get(layout, 0) + 1
                    for form, _, _ in asked:
                        forms[form] = forms.get(form, 0) + 1
                    continue
                made = question_row(tok, tok.decode(list(c.ids)), tok.decode(list(other.ids)),
                                    c.lang, rng, context, layout, n)
                if made is None:
                    continue
                ids, asked = made
                epoch[j] = dataclasses.replace(c, ids=ids, key=f"{c.key}?")
                converted[c.key] += 1
                rows += 1
                targets += len(ids) + 1
                read[layout] = read.get(layout, 0) + 1
                for form, _, _ in asked:
                    forms[form] = forms.get(form, 0) + 1
        return {"question_rows": rows, "question_targets": targets,
                "question_forms": dict(sorted(forms.items())), "question_layouts": dict(sorted(read.items()))}

    def _asked_rows(self, tok, c: Chunk, other: Chunk, rng: random.Random, context: int, layout: str, n: int):
        """A long passage in rows of the context: each passage it joins an excerpt and
        its questions, or that passage itself where it gives none. Returns the rows' ids
        one after another, the questions, the rows' sizes and how many ask; None when
        none does."""
        ids, asked, pieces, questions, start = array("I"), [], [], 0, 0
        source = tok.decode(list(other.ids))
        for size in c.pieces or (len(c.ids),):
            part = c.ids[start:start + size]
            start += size
            made = question_row(tok, tok.decode(list(part)), source, c.lang, rng, context, layout, n)
            row = made[0] if made else part
            if made:
                asked += made[1]
                questions += 1
            ids.extend(row)
            pieces.append(len(row))
        return (ids, asked, tuple(pieces), questions) if questions else None

    def units(self, epoch: int) -> int:
        """The plan's places in epoch `epoch`: rows, or units of `span` rows."""
        return self.rows[epoch] - len(self.replaced[epoch]) + len(self.chunks[epoch])

    def count(self, epoch: int) -> int:
        """The rows of epoch `epoch`."""
        return self.units(epoch) * self.span

    def book_rows(self, epoch: int) -> list[int]:
        """The rows of epoch `epoch` that hold passages, each passage's `span` rows in order."""
        return [p * self.span + k for p in self.places[epoch] for k in range(self.span)]

    def long_rows(self, epoch: int) -> list[int]:
        """The rows of epoch `epoch` that the trainer reads `span` at a time: the prose
        passages'. A passage asked in questions keeps rows of the context."""
        if self.span == 1:
            return []
        return [p * self.span + k for p, c in zip(self.places[epoch], self.chunks[epoch], strict=True)
                if not c.key.endswith("?") for k in range(self.span)]

    def packed(self, recs, context, eos, seed, epoch, tok, layouts, *, trace=None):
        seqs, fill = packed(recs, context, eos, seed, epoch, tok, layouts,
                            level_prefix=self.prefix if epoch == 0 else 0, trace=trace)
        if self.span > 1:
            return self._spanned(seqs, context, eos, epoch, trace)
        if not self.chunks[epoch]:
            return seqs, fill
        out = np.full((self.count(epoch), context), -1, dtype=np.int32)
        nsm = np.ones(len(out), dtype=bool)
        nsm[self.places[epoch]] = False
        if self.fixed:
            keep = np.ones(len(seqs), dtype=bool)
            keep[self.replaced[epoch]] = False
            out[nsm] = seqs.numpy()[keep]
        else:
            out[nsm] = seqs.numpy()
        if trace is not None:
            positions = np.full(len(seqs), -1, dtype=np.int64)
            positions[keep if self.fixed else slice(None)] = np.flatnonzero(nsm)
            trace.remap(positions)
        for i, c in zip(self.places[epoch], self.chunks[epoch], strict=True):
            out[i, 0] = out[i, c.size] = eos
            out[i, 1:c.size] = c.ids
        return torch.from_numpy(out), float((out >= 0).mean())

    def _spanned(self, seqs: torch.Tensor, context: int, eos: int, epoch: int, trace=None):
        """`packed` in units of `span` rows: each unit one row of span x context, then the
        rows again. A passage's unit is its long row; an NSM unit is its rows side by side."""
        k, units = self.span, self.rows[epoch]
        nsm = seqs.numpy()
        if len(nsm) < units * k:                # the last unit's empty rows
            empty = np.full((units * k - len(nsm), context), -1, dtype=np.int32)
            empty[:, 0] = eos
            nsm = np.concatenate([nsm, empty])
        wide = nsm.reshape(units, k * context)
        out = np.full((self.units(epoch), k * context), -1, dtype=np.int32)
        nsm_at = np.ones(len(out), dtype=bool)
        nsm_at[self.places[epoch]] = False
        keep = np.ones(units, dtype=bool)
        if self.fixed:
            keep[self.replaced[epoch]] = False
        out[nsm_at] = wide[keep]
        if trace is not None:                   # an NSM row's new row: its unit's place, then its row in it
            unit_at = np.full(units, -1, dtype=np.int64)
            unit_at[keep] = np.flatnonzero(nsm_at)
            rows = np.arange(len(seqs), dtype=np.int64)
            positions = unit_at[rows // k] * k + rows % k
            positions[unit_at[rows // k] < 0] = -1
            trace.remap(positions)
        for i, c in zip(self.places[epoch], self.chunks[epoch], strict=True):
            if c.key.endswith("?"):                 # asked: a row of the context for each of its rows
                at = 0
                for j in range(k):
                    row = out[i, j * context:(j + 1) * context]
                    row[0] = eos
                    if j < len(c.pieces):
                        size = c.pieces[j]
                        row[1:size + 1] = c.ids[at:at + size]
                        row[size + 1] = eos
                        at += size
                continue
            out[i, 0] = out[i, c.size] = eos
            out[i, 1:c.size] = c.ids
        if trace is not None:                   # the corpus's long records: each in its unit's first row
            longs = [(i, c) for i, c in zip(self.places[epoch], self.chunks[epoch], strict=True)
                     if isinstance(c, Long)]
            if longs:
                trace.whole(np.array([i * k for i, c in longs for _ in c.kinds], dtype=np.int64),
                            [kind for _, c in longs for kind in c.kinds],
                            np.array([n for _, c in longs for n in c.pieces], dtype=np.int64),
                            np.array([n for _, c in longs for n in c.answers], dtype=np.int64))
        out = out.reshape(-1, context)
        return torch.from_numpy(out), float((out >= 0).mean())


# ------------------------------------------------------------------ skills
#
# The skill stream brings into the main training what the foundations
# research found teaches symbolic skills (experiments/README.md):
#
# - fresh records from a generator, never a fixed pool (F1): each epoch
#   draws its own, by the run's seed and the epoch;
# - a split by a hash of a canonical key, the operands of symmetric inputs
#   sorted (F7): a held-out problem never enters training. A kind with at
#   most FACT_LIMIT problems is a table of facts: trained in full, tested
#   on recall;
# - a small share (F10): at 0.87% of the tokens the release's symbolic
#   records cost the rest of the corpus nothing measurable, at 5% about
#   twice their share;
# - steps to 90% exact match on held-out records as the measure
#   (`evaluate.skills`).
#
# How often each skill comes is a schedule's choice (`SCHEDULES`). `uniform`
# is the default: in catalogue C3 (F17) schedules that take data off
# mastered skills forget a third of them, and none ends above it. A schedule
# added here never takes a mastered skill below its uniform share:
# `ordered` only brings the skills with prerequisites in later.
#
# How much of the run is skills is either a share of each epoch's rows
# (`share`), or records per skill over the whole run (`records`): the run
# then reads the corpus for its epochs and the skill rows on top of them,
# so its steps grow with the skills' data, and a profile (`PROFILES`) says
# where in the run those rows come (training/skills-over-text.md).

TEST_SHARE = 16           # a problem is held out when the crc32 of its key % 16 == 0
FACT_LIMIT = 150          # a kind with at most this many problems is a table of facts
THRESHOLD = 0.9           # a skill passes at 90% of its held-out records exactly right


def canonical_key(payload: dict) -> str:
    """A problem without its wording, and without order where order does
    not matter: the operands of a sum, a product, a comparison or a gcd are
    sorted, so a held-out problem's mirror (b+a for a+b) is held out too.
    The rule of experiments/catalogue/run.py."""
    p = {k: v for k, v in payload.items() if k not in ("key", "variant")}
    expr = p.get("expr")
    if isinstance(expr, str):
        gcd = re.fullmatch(r"gcd\((\d+),(\d+)\)", expr)
        if gcd:
            p["expr"] = "gcd(" + ",".join(sorted(gcd.groups(), key=int)) + ")"
        for op in "+*?":
            parts = [x.strip() for x in expr.split(op)]
            if len(parts) > 1 and all(x.isdigit() for x in parts):
                p["expr"] = op.join(sorted(parts, key=int))
    return json.dumps(p, sort_keys=True, default=str, ensure_ascii=False)


def is_test(key: str) -> bool:
    """Whether a problem is held out: one in TEST_SHARE, by its key alone."""
    return zlib.crc32(key.encode("utf-8")) % TEST_SHARE == 0


# The facts the release holds out for the probe (`nsm/release.py`, `PROBE`: sum:3+4, sum:2+6,
# mul:6x7) in every form a symbolic record writes in digits, a step's line included
PROBE_FACTS = re.compile(r"(?<!\d)(?<!\d\.)(?:3\+4|4\+3|7-[34]|2\+6|6\+2|8-[26]|6\*7|7\*6|42(?://|/|:)[67])"
                         r"(?!\d)(?!\.\d)")


class Symbolic:
    """The skill generators of `nsm.core.symbolic`. A source of skills
    gives its `kinds`, the `facts` among them, and `draw(kind, rng, lang,
    split)`: the text of one fresh record in the corpus format ("> question",
    then "< answer") and its problem's canonical key, a train or a test
    problem as `split` says (a table of facts has no split). `replaces`
    is the release's record type these generators draw anew.

    Where `nsm.core.symbolic` streams records itself (`draw`, `is_fact`:
    the pilot's catalogue, 79 kinds), its own split is used. Before it
    does (27 kinds), the split is made here: the same rule, a problem drawn
    again until it lands on its split."""

    name = "symbolic"
    replaces = "symbolic"
    _facts: frozenset | None = None          # the same in every instance: found once

    def __init__(self):
        from nsm.core import symbolic
        self.module = symbolic
        self.kinds = tuple(symbolic.KINDS)
        self.streams = hasattr(symbolic, "draw") and hasattr(symbolic, "is_fact")
        self.languages: dict = {}

    @property
    def facts(self) -> frozenset:
        if Symbolic._facts is None:
            if self.streams:
                Symbolic._facts = frozenset(k for k in self.kinds if self.module.is_fact(k))
            else:
                Symbolic._facts = frozenset(k for k in self.kinds if self._universe(k) <= FACT_LIMIT)
        return Symbolic._facts

    @property
    def needs(self) -> dict[str, tuple[str, ...]]:
        """Each kind's prerequisites, as the pilot's graph gives them (none
        where the kinds do not say); a kind in words has its sibling's."""
        kinds = self.module.KINDS
        return {k: tuple(getattr(kinds[self.siblings.get(k, k)], "needs", ())) for k in self.kinds}

    @property
    def beyond(self) -> dict[str, str]:
        """Each kind whose answer one pass does not compute and the kind that
        writes its steps (`Kind.written`, paper §3.3); a kind in words goes
        with its sibling, whose problems it says."""
        kinds = self.module.KINDS
        written = {k: getattr(kinds[self.siblings.get(k, k)], "written", "") for k in self.kinds}
        return {k: w for k, w in written.items() if w}

    @property
    def siblings(self) -> dict[str, str]:
        """Each kind in words and the kind in digits whose problems it says
        (`Kind.sibling`, the same canonical key): none before
        `nsm.core.symbolic` has kinds in words."""
        return {k: v.sibling for k, v in self.module.KINDS.items() if getattr(v, "sibling", "")}

    def draw(self, kind: str, rng: random.Random, lang: str, split: str) -> tuple[str, str]:
        """(text, canonical key) of one record of `kind` in `lang` on `split`.
        A train record never shows a fact the probe holds out (`shows_probe_fact`):
        such a problem is drawn again, so `probe` stays unseen with skills too."""
        if self.streams:
            for _ in range(1000):
                sample = self.module.draw(kind, rng, lang, split)
                if split != "train" or not self.shows_probe_fact(kind, sample):
                    return sample.text, sample.key
            raise RuntimeError(f"{kind}: no train problem without a probe fact in 1,000 draws")
        fact = kind in self.facts
        for _ in range(10_000):
            problem = self._problem(kind, rng)
            key = canonical_key(dataclasses.asdict(problem))
            if fact or is_test(key) == (split == "test"):
                return self._text(problem, lang), key
        raise RuntimeError(f"{kind}: no {split} problem in 10,000 draws")

    def shows_probe_fact(self, kind: str, sample) -> bool:
        """Whether a record shows 3 + 4, 2 + 6 or 6 × 7 in any form (`PROBE_FACTS`):
        in its text, and for a kind in words also in its sibling's digits, steps
        included, as the same problem renders them."""
        if PROBE_FACTS.search(sample.text.replace(" ", "")):
            return True
        if not hasattr(self, "_siblings"):
            self._siblings = self.siblings
        sibling = self._siblings.get(kind)
        if not sibling:
            return False
        if "en" not in self.languages:
            from nsm.core.realize import Language
            self.languages["en"] = Language.load("en")
        digits = self.module.render(self.languages["en"], dataclasses.replace(sample.record, kind=sibling))
        return bool(PROBE_FACTS.search(digits.replace(" ", "")))

    # --- before nsm.core.symbolic streams: its 27 kinds, drawn and split here
    def _problem(self, kind: str, rng: random.Random):
        # the size tier and the wording come from the draw, as `made` takes them from the index
        return self.module._build(kind, rng, rng.randrange(1 << 16))

    def _text(self, problem, lang: str) -> str:
        if lang not in self.languages:
            from nsm.core.realize import Language
            self.languages[lang] = Language.load(lang)
        return self.module.render(self.languages[lang], problem)

    def _universe(self, kind: str, draws: int = 3000) -> int:
        """Distinct problems in `draws` draws: a lower bound on a kind's universe."""
        rng = random.Random(f"universe:{kind}")
        return len({canonical_key(dataclasses.asdict(self._problem(kind, rng))) for _ in range(draws)})


GENERATORS = {"symbolic": Symbolic}

NOTATIONS = ("digits", "both")   # the skills' numbers in digits, or in digits and in words
BATCH = 256                # records a seeded batch of a part's fresh records
POOL_RECORDS = 50_000      # a part that needs more records than this draws them in worker processes
_gens: dict = {}           # a process's own instance of each source of skills


WORD = re.compile(r"[^\W\d_]+(?:['’ʼ][^\W\d_]+)*")   # «дев'ять» is one word


def number_words(lang: str) -> frozenset[str]:
    """The words a language says numbers with, lower case: its numerals in
    every case and gender, and each word of the numbers 1–99 said on their
    own (`nsm.core.arithmetic.number`), and of the hundreds and thousands
    where `nsm.core.number_words` says them. A joining word («y» of
    «treinta y uno») is left out: it is a word of every text."""
    found = _number_words.get(lang)
    if found is None:
        from nsm.core import arithmetic
        from nsm.core.realize import Language
        language = Language.load(lang)
        said: list[str] = []

        def forms(v):
            if isinstance(v, dict):
                for w in v.values():
                    forms(w)
            elif isinstance(v, str):
                said.append(v)

        forms(language.numerals)
        for n in range(1, 100):
            try:
                said.append(arithmetic.number(language, n))
            except (KeyError, TypeError, ValueError):
                pass
        try:
            from nsm.core import number_words as nw
            said += [nw.say(language, n) for n in (*range(100, 1000, 100), 1000, 2000, 5000)]
        except (ImportError, AttributeError, KeyError, TypeError, ValueError):
            pass
        alone = {w.lower() for text in said if len(WORD.findall(text)) == 1 for w in WORD.findall(text)}
        joined = {w.lower() for text in said for w in WORD.findall(text)}
        joiners = {w for w in joined - alone if len(w) <= 2}
        found = _number_words[lang] = frozenset(joined - joiners)
    return found


_number_words: dict[str, frozenset[str]] = {}
DIGIT = re.compile(r"\d")


def answer_lines(text: str) -> list[str]:
    """A record's answer lines ("< …"), in order."""
    return [line for line in text.split("\n") if line.startswith("< ")]


def shape(text: str) -> tuple:
    """What a scrambled answer must keep: how many answers a record has,
    and which of them are written with digits."""
    return tuple(bool(DIGIT.search(a)) for a in answer_lines(text))


PERM = str.maketrans("0123456789", "7305918246")     # catalogue C2's: no digit stays itself


def wrong_numbers(line: str, lang: str) -> str:
    """A line with its numbers made wrong in their own notation: every
    digit through PERM, and every number word to the next one of the
    language's (`number_words`, in order), its capital kept."""
    words = sorted(number_words(lang))
    after = {w: words[(i + 1) % len(words)] for i, w in enumerate(words)} if len(words) > 1 else {}

    def swap(m: re.Match) -> str:
        w = m.group(0)
        new = after.get(w.lower())
        return w if new is None else (new[:1].upper() + new[1:] if w[:1].isupper() else new)

    return WORD.sub(swap, line.translate(PERM))


def scrambled(text: str, donor: str, lang: str | None = None) -> str:
    """The record with the answers of another one, line for line, and, given
    its language, their numbers made wrong (`wrong_numbers`): the same
    questions, notation and text shape, and no answer or step of an answer
    that holds."""
    theirs = iter(answer_lines(donor))
    return "\n".join((wrong_numbers(a, lang) if lang else a) if line.startswith("< ") and (a := next(theirs))
                     else line for line in text.split("\n"))


def _texts(args: tuple) -> list[tuple[str, str, str]]:
    """(kind, language, text) of one batch of fresh records, drawn by its
    own seed: the same batch whichever process draws it. With `scramble`,
    each record takes the answers of another record of its kind and
    language whose answers have the same shape (`shape`), drawn next by
    the same seed, with their numbers made wrong (`scrambled`): the
    control a claim of transfer needs (rule 4 of experiments/README.md)."""
    generators, kinds, shares, langs, seed, split, n, *rest = args
    scramble = bool(rest and rest[0])
    if generators not in _gens:
        _gens[generators] = GENERATORS[generators]()
    gens = _gens[generators]
    rng = random.Random(seed)
    out = []
    for kind in rng.choices(kinds, shares, k=n):
        lang = rng.choice(langs)
        text = gens.draw(kind, rng, lang, split)[0]
        if scramble:
            for _ in range(50):
                donor = gens.draw(kind, rng, lang, split)[0]
                if shape(donor) == shape(text) and answer_lines(donor) != answer_lines(text):
                    text = scrambled(text, donor, lang)
                    break
            else:
                text = scrambled(text, text, lang)       # no donor of its shape: its own numbers made wrong
        out.append((kind, lang, text))
    return out


def workers() -> int:
    """Processes that draw a large part's records: NSM_SKILL_WORKERS, or the
    machine's cores but one, at most 8; 1 draws them here."""
    import os
    return max(1, int(os.environ.get("NSM_SKILL_WORKERS", min(8, (os.cpu_count() or 2) - 1))))


class Uniform:
    """Every skill an equal share of the stream, from the first step to the last."""

    name = "uniform"
    progressive = False      # whether the weights depend on how far the run has gone

    def __init__(self, kinds: tuple[str, ...], state: dict | None = None, **_):
        self.kinds = kinds

    def weights(self, progress: float | None = None) -> dict[str, float]:
        """The share of each skill in the records drawn next; `progress`,
        from 0 to 1, is where in the run they come (given to a
        `progressive` schedule only)."""
        return {k: 1.0 / len(self.kinds) for k in self.kinds}

    def update(self, step: int, accuracy: dict[str, float]) -> None:
        """After each evaluation of the skills: each one's share of its
        held-out records exactly right, at `step`. A gated schedule moves
        a skill that passed to replay here; a progress schedule keeps
        each skill's rise."""

    def state(self) -> dict:
        """What a resumed run needs to go on as this one would."""
        return {}


def depths(kinds, needs: dict[str, tuple[str, ...]]) -> dict[str, int]:
    """Each kind's longest chain of prerequisites among `kinds`: 0 for a
    kind that needs none of them."""
    found: dict[str, int] = {}

    def depth(k: str, path: frozenset) -> int:
        if k not in found:
            below = [n for n in needs.get(k, ()) if n in kinds and n not in path]
            found[k] = 1 + max(depth(n, path | {k}) for n in below) if below else 0
        return found[k]

    for k in kinds:
        depth(k, frozenset())
    return found


class Ordered(Uniform):
    """Easier skills first, and never at the cost of a skill already in.
    A skill comes in at its full weight once the run is `warmup × depth ÷
    deepest` of the way through, its depth being its longest chain of
    prerequisites (`needs`, the pilot's graph); before that it has `floor`
    of it. The weights are normalised, so the skills already in share what
    the others leave: a skill never falls below its uniform share once it
    is in, and the skills with no prerequisites never do (F17). After the
    warm-up every skill has its uniform share."""

    name = "ordered"
    progressive = True

    def __init__(self, kinds: tuple[str, ...], state: dict | None = None,
                 options: dict | None = None, needs: dict | None = None, **_):
        super().__init__(kinds)
        o = options or {}
        self.warmup, self.floor = float(o.get("warmup", 0.3)), float(o.get("floor", 0.1))
        if not 0 < self.warmup <= 1 or not 0 <= self.floor <= 1:
            raise ValueError(f"skills.warmup is in (0, 1] and skills.floor in [0, 1]: "
                             f"{self.warmup}, {self.floor}")
        self.depth = depths(kinds, needs or {})
        deepest = max(self.depth.values(), default=0) or 1
        self.start = {k: self.warmup * self.depth[k] / deepest for k in kinds}

    def weights(self, progress: float | None = None) -> dict[str, float]:
        at = 1.0 if progress is None else progress
        f = {k: 1.0 if at >= self.start[k] else self.floor for k in self.kinds}
        total = sum(f.values())
        return {k: v / total for k, v in f.items()}


class Gated(Uniform):
    """Catalogue C3c's gate: a skill is mastered once its held-out records
    are `gate` (97%) right in `gate_checks` (2) evaluations in a row, and
    stays so; the mastered skills share `kept` (20%) of the stream, the
    others the rest, evenly. With a stricter gate than C3's 90% in one
    check, this cut no longer makes the mastered forget (F17): it ended
    at 51.7 skills against the uniform mix's 50.0. It follows the
    evaluations (`adaptive`), so a run draws its skill records as it
    reaches them (`SkillStream.due`)."""

    name = "gated"
    adaptive = True

    def __init__(self, kinds: tuple[str, ...], state: dict | None = None,
                 options: dict | None = None, **_):
        super().__init__(kinds)
        o = options or {}
        self.gate, self.checks = float(o.get("gate", 0.97)), int(o.get("gate_checks", 2))
        self.kept = float(o.get("kept", 0.2))
        if not 0 < self.gate <= 1 or self.checks < 1 or not 0 < self.kept < 1:
            raise ValueError(f"skills.gate is in (0, 1], skills.gate_checks at least 1, skills.kept in (0, 1): "
                             f"{self.gate}, {self.checks}, {self.kept}")
        state = state or {}
        self.streak: dict[str, int] = dict(state.get("streak", {}))
        self.mastered: dict[str, int] = dict(state.get("mastered", {}))   # kind → step it was mastered

    def update(self, step: int, accuracy: dict[str, float]) -> None:
        for kind, acc in accuracy.items():
            self.streak[kind] = self.streak.get(kind, 0) + 1 if acc is not None and acc >= self.gate else 0
            if self.streak[kind] >= self.checks and kind not in self.mastered:
                self.mastered[kind] = step

    def weights(self, progress: float | None = None) -> dict[str, float]:
        done = [k for k in self.kinds if k in self.mastered]
        live = [k for k in self.kinds if k not in self.mastered]
        if not done or not live:
            return super().weights()
        return {**{k: (1 - self.kept) / len(live) for k in live}, **{k: self.kept / len(done) for k in done}}

    def state(self) -> dict:
        return {"streak": self.streak, "mastered": self.mastered}


SCHEDULES = {"uniform": Uniform, "ordered": Ordered, "gated": Gated}


# ------------------------------------------------------------------ the share over the run

PROFILES = ("even", "rising", "late", "blocks")


def _option(options: dict | None, key: str, default: float) -> float:
    return float((options or {}).get(key, default))


def peak(profile: str, mean: float, options: dict | None = None) -> float:
    """The highest share of skill rows the profile reaches."""
    if profile == "rising":
        return mean * (2 - _option(options, "rise_from", 0.25))
    if profile == "late":
        return _option(options, "phase_share", 0.8)
    if profile == "blocks":
        return 1.0
    return mean


def before(profile: str, mean: float, at: np.ndarray, options: dict | None = None) -> np.ndarray:
    """The skill rows that come before `at` (a point of the run from 0 to 1,
    by rows), as a share of all the run's rows: the integral of the
    profile's share up to `at`. Every profile averages `mean`.

    even    the same share all through;
    rising  a share growing in a straight line, from `rise_from` of the
            mean (0.25) to 2 − that at the end;
    late    none, then `phase_share` (0.8) of the rows in a last phase as
            long as the skill rows need (annealing: it takes in the decay);
    blocks  `blocks` (10) blocks of skill rows alone, one in the middle of
            each tenth of the run, none between them."""
    at = np.clip(np.asarray(at, dtype=np.float64), 0.0, 1.0)
    if profile == "even":
        return mean * at
    if profile == "rising":
        a = _option(options, "rise_from", 0.25)
        return mean * (a * at + (1 - a) * at * at)
    if profile == "late":
        p = _option(options, "phase_share", 0.8)
        return p * np.maximum(0.0, at - (1 - mean / p))
    if profile == "blocks":
        b = int(_option(options, "blocks", 10))
        k = np.floor(at * b)
        length = mean / b
        return mean * k / b + np.clip(at - k / b - (1 / b - length) / 2, 0.0, length)
    raise ValueError(f"skills.profile is one of {PROFILES}: {profile!r}")


class Plan:
    """Where a run's skill rows go, when it is sized by records per skill:
    `text` rows of the corpus in each epoch, `skills` skill rows in all,
    laid out by the profile over the run's rows (`before`). An epoch is
    its corpus rows and the skill rows that come between its first corpus
    row and the next epoch's; the skill rows of an epoch are drawn in
    `chunks` parts, or more of at most `part_rows` rows each (about 94,000
    records, a few hundred megabytes while drawn), so a schedule that
    changes over the run (`ordered`) changes within an epoch too."""

    def __init__(self, text: list[int], skills: int, profile: str = "even",
                 options: dict | None = None, chunks: int = 8, part_rows: int = 8192):
        if profile not in PROFILES:
            raise ValueError(f"skills.profile is one of {PROFILES}: {profile!r}")
        if not text or min(text) <= 0 or skills < 0:
            raise ValueError(f"a plan needs corpus rows in every epoch: {text}, {skills}")
        self.profile, self.options, self.chunks, self.part_rows = profile, dict(options or {}), chunks, part_rows
        self.total = sum(text) + skills
        self.skills = skills
        self.mean = skills / self.total
        top = peak(profile, self.mean, options)
        if profile == "rising" and not 0 <= _option(options, "rise_from", 0.25) <= 1:
            raise ValueError("skills.rise_from is the share at the start over the mean, from 0 to 1")
        if profile == "blocks" and (self.mean >= 1 or int(_option(options, "blocks", 10)) < 1):
            raise ValueError("skills.blocks needs a block at least, and corpus rows between blocks")
        if profile != "blocks" and (top >= 1 or self.mean > top):
            raise ValueError(f"the {profile} profile would need a share of {max(top, self.mean):.3f} of "
                             f"the rows (an average {self.mean:.3f}): below 1, or the corpus stops")
        g = np.arange(self.total + 1)
        cum = np.floor(self.total * before(profile, self.mean, g / self.total, options) + 0.5).astype(np.int64)
        cum = np.maximum.accumulate(cum)
        cum = g + np.minimum.accumulate(cum - g)          # at most one skill row a row
        self.is_skill = np.diff(cum) > 0
        if int(self.is_skill.sum()) != skills:
            raise RuntimeError(f"the plan placed {int(self.is_skill.sum())} skill rows, not {skills}")
        corpus_at = np.flatnonzero(~self.is_skill)
        firsts = np.cumsum([0, *text[:-1]])
        self.bounds = [0, *(int(corpus_at[f]) for f in firsts[1:]), self.total]

    def skill_rows(self, epoch: int) -> int:
        lo, hi = self.bounds[epoch], self.bounds[epoch + 1]
        return int(self.is_skill[lo:hi].sum())

    def at(self, epoch: int) -> torch.Tensor:
        """Which of the epoch's rows are skill rows."""
        lo, hi = self.bounds[epoch], self.bounds[epoch + 1]
        return torch.from_numpy(self.is_skill[lo:hi].copy())

    def parts(self, epoch: int) -> list[tuple[int, float]]:
        """The epoch's skill rows in parts, in order: the rows of each and
        where in the run they come (their middle, 0 to 1)."""
        lo, hi = self.bounds[epoch], self.bounds[epoch + 1]
        where = np.flatnonzero(self.is_skill[lo:hi]) + lo
        if not len(where):
            return []
        n = max(min(self.chunks, len(where)), -(-len(where) // self.part_rows))
        return [(len(p), float((p.mean() + 0.5) / self.total)) for p in np.array_split(where, n)]


def blocks(rec: Record) -> Record:
    """The record with its answers as whole blocks, for `evaluate.skills`:
    a line "< …" and the lines after it up to the next question, so an
    answer of several lines (a count, one number a line) is right only when
    every line is. Spans as `answered` makes them."""
    spans: list[list[int]] = []
    open_ = False
    lines = lines_of(rec.text)
    for number, (start, end, is_answer) in enumerate(lines):
        if is_answer:
            spans.append([start, end, number])
            open_ = True
        elif rec.text.startswith("> ", start):
            open_ = False
        elif open_:
            spans[-1][1] = end
    last_line_end = lines[-1][1] if lines else 0
    for start, end, number in spans:
        first = next(k for k, s in enumerate(rec.starts) if s > start)
        last = next((k for k, s in enumerate(rec.starts) if s > end), len(rec.ids))
        if last == len(rec.ids) and end == last_line_end:
            last += 1                  # the closing <|endoftext|>
        rec.answers.append((first, last, number))
    return rec


class SkillStream:
    """Fresh records of the skills, drawn while training. Each epoch packs
    its own into rows of their own (`rows`) and spreads them among the
    corpus's rows (`mixed`): `share` of the epoch's rows in all, or, for a
    run sized by `records` per skill, as many as the run's `Plan` gives the
    epoch, where it puts them. The schedule decides how often each skill
    comes, asked once an epoch (or once a part of an epoch, with a plan); a
    record's language is drawn from `langs` in equal shares.

    `generators` names the source of the skills (`GENERATORS`), `kinds`
    the skills it draws (all of them by default), `state` what `state()`
    gave a run that is resumed. `profile` and `options` (the config's
    `[skills]`: `rise_from`, `phase_share`, `blocks`, `warmup`, `floor`)
    shape the plan and the schedule.

    `notation` is `digits`, the kinds in digits alone, or `both`: the
    kinds in words too, each with its sibling in digits sharing one
    skill's records, half each, so a run trains as many rows either way.
    `scramble` gives every record the answers of another of its kind
    (`_texts`). With `limits`, the kinds whose answer one pass does not
    compute (the source's `beyond`: `mul_large`, `binary_enc`, `div_mod`)
    are left out with their kinds in words; the kinds that write their
    steps stay (paper §3.3)."""

    def __init__(self, tok: Tokenizer, langs, context: int, eos: int, seed: int, share: float | None = None,
                 schedule: str = "uniform", generators: str = "symbolic", kinds=None,
                 state: dict | None = None, records: int | None = None, profile: str = "even",
                 options: dict | None = None, notation: str = "digits", scramble: bool = False,
                 limits: bool = False):
        if (share is None) == (records is None):
            raise ValueError("the skill stream takes skills.share or skills.records, one of them")
        if share is not None and not 0 < share < 1:
            raise ValueError(f"skills.share is a share of the rows, above 0 and below 1: {share}")
        if records is not None and records < 1:
            raise ValueError(f"skills.records is records per skill over the run, at least 1: {records}")
        if profile not in PROFILES or (share is not None and profile != "even"):
            raise ValueError(f"skills.profile is one of {PROFILES}, and needs skills.records: {profile!r}")
        if schedule not in SCHEDULES:
            raise ValueError(f"skills.schedule is one of {sorted(SCHEDULES)}: {schedule!r}")
        if share is not None and (SCHEDULES[schedule].progressive or getattr(SCHEDULES[schedule], "adaptive", False)):
            raise ValueError(f"skills.schedule {schedule!r} follows the run as it goes: it needs skills.records")
        if generators not in GENERATORS:
            raise ValueError(f"skills.generators is one of {sorted(GENERATORS)}: {generators!r}")
        if notation not in NOTATIONS:
            raise ValueError(f"skills.notation is one of {NOTATIONS}: {notation!r}")
        if scramble and records is None:
            raise ValueError("skills.scramble needs skills.records")
        self.gens = GENERATORS[generators]()
        siblings = dict(getattr(self.gens, "siblings", {}))
        if notation == "both" and not siblings:
            raise ValueError(f"skills.notation both needs kinds in words, and {generators} has none yet")
        beyond = dict(getattr(self.gens, "beyond", {})) if limits else {}
        if limits and not beyond:
            raise ValueError(f"skills.limits needs kinds marked beyond one pass, and {generators} has none")
        self.kinds = tuple(k for k in (kinds or (k for k in self.gens.kinds if notation == "both" or k not in siblings))
                           if k not in beyond)
        unknown = set(self.kinds) - set(self.gens.kinds)
        if unknown:
            raise ValueError(f"skills.kinds names no kind of {generators}: {sorted(unknown)}")
        self.left_out = {k: w for k, w in beyond.items() if k in (kinds or self.gens.kinds)}   # kind → its steps
        missing = sorted({w for w in self.left_out.values() if w not in self.kinds})
        if missing and not kinds:
            raise ValueError(f"skills.limits leaves kinds out for their written steps, and those are not drawn: {missing}")
        self.notation, self.scramble = notation, scramble
        paired = {k for w, d in siblings.items() if w in self.kinds and d in self.kinds for k in (w, d)}
        self.units = {k: 0.5 if k in paired else 1.0 for k in self.kinds}   # a skill's share of records
        self.skills = sum(self.units.values())
        self.tok, self.langs, self.context, self.eos = tok, list(langs), context, eos
        self.seed, self.share, self.records_each, self.profile = seed, share, records, profile
        self.options = dict(options or {})
        self.facts = frozenset(self.gens.facts) & set(self.kinds)
        state = state or {}
        self.schedule = SCHEDULES[schedule](self.kinds, state.get("schedule"), options=self.options,
                                            needs=getattr(self.gens, "needs", {}))
        self.plan: Plan | None = None
        self.per_row: float | None = None                              # records a row, measured
        self._pool = None                                              # worker processes, once needed
        self._ahead: dict = {}                                         # part key → its rows, being drawn
        self._drawer = None                                            # the thread that draws them
        self._lock = threading.Lock()                                  # `drawn` and `tally`, between the two
        self.pending: dict[int, list] = {}                             # a lazy epoch's parts not drawn yet
        self.passed: dict[str, int] = dict(state.get("passed", {}))   # kind → step it first passed
        self.passed_records: dict[str, int] = dict(state.get("passed_records", {}))   # … records it had then
        self.drawn: dict[str, dict] = dict(state.get("drawn", {}))    # epoch (.part) → the weights it drew by
        self.tally: dict[str, list] = dict(state.get("tally", {}))    # epoch (.part) → [rows, records a kind]

    def state(self) -> dict:
        with self._lock:
            return {"schedule": self.schedule.state(), "passed": dict(self.passed), "drawn": dict(self.drawn),
                    "passed_records": dict(self.passed_records), "tally": dict(self.tally)}

    def by_units(self, weights: dict[str, float]) -> dict[str, float]:
        """A schedule's weights with each kind's share of its skill (`units`):
        the same weights where every kind is a skill of its own."""
        if all(u == 1.0 for u in self.units.values()):
            return weights
        found = {k: w * self.units.get(k, 1.0) for k, w in weights.items()}
        total = sum(found.values()) or 1.0
        return {k: w / total for k, w in found.items()}

    def records_per_row(self, layouts: dict[str, float] | None = None, rows: int = 400) -> float:
        """Records a skill row holds, from about `rows` rows of records drawn
        by the uniform weights; the same in every run of these skills."""
        recs = self.records(random.Random("skills-per-row"), rows * (self.context - 1),
                            self.by_units(Uniform(self.kinds).weights()))
        kept = {k: v for k, v in (layouts or {}).items() if k != "plain" and v > 0}
        return len(recs) / packed_count(recs, self.context, 0, 0, self.tok if kept else None, kept or None)

    def plan_run(self, text: list[int], layouts: dict[str, float] | None = None) -> Plan:
        """The plan of a run sized by records: `text`, the corpus rows of each
        epoch, and the skill rows that `records` per skill take, at the
        records a row measured here."""
        self.per_row = self.records_per_row(layouts)
        skills = max(1, round(self.records_each * self.skills / self.per_row))
        self.plan = Plan(text, skills, self.profile, self.options)
        return self.plan

    def draw(self, kind: str, rng: random.Random, split: str,
             lang: str | None = None) -> tuple[str, str, str]:
        """(language, text, canonical key) of one record of `kind` whose
        problem is on `split`, "train" or "test"; a table of facts is both."""
        lang = lang or rng.choice(self.langs)
        return (lang, *self.gens.draw(kind, rng, lang, split))

    def records(self, rng: random.Random, tokens: int, weights: dict[str, float]) -> list[Record]:
        """Fresh training records, each skill drawn by its weight, until they
        hold `tokens` tokens with their separators."""
        kinds = [k for k in self.kinds if weights.get(k, 0) > 0]
        shares = [weights[k] for k in kinds]
        found: list[Record] = []
        have = 0
        while have < tokens:
            drawn = [(kind, *self.draw(kind, rng, "train")) for kind in rng.choices(kinds, shares, k=256)]
            encoded = self.tok.encode_batch([text for _, _, text, _ in drawn], add_special_tokens=False)
            for (kind, lang, text, _), enc in zip(drawn, encoded):
                rec = Record(lang, "skills", len(found), text, enc.ids, [], kind)
                if rec.size + 1 <= self.context:
                    found.append(rec)
                    have += rec.size
        return found

    def batched(self, key: str, tokens: int, weights: dict[str, float], pool_records: int = POOL_RECORDS) -> list[Record]:
        """Fresh training records of one part of a plan (`key`), each skill
        drawn by its weight, until they hold `tokens` tokens with their
        separators. They come in batches of BATCH, each seeded by the run's
        seed, the part and its number, and are cut at the record that fills
        `tokens`: the same records whether worker processes draw the batches
        (a part of more than `pool_records` records) or this one does."""
        kinds = [k for k in self.kinds if weights.get(k, 0) > 0]
        shares = [weights[k] for k in kinds]
        per_record = (self.context - 1) / (self.per_row or 10.0)          # tokens, about
        expected = int(tokens / per_record * 1.05) + 1
        pool = None
        if expected > pool_records and workers() > 1:
            if self._pool is None:
                import concurrent.futures
                import multiprocessing
                self._pool = concurrent.futures.ProcessPoolExecutor(
                    workers(), mp_context=multiprocessing.get_context("spawn"))
            pool = self._pool
        found: list[Record] = []
        have, b = 0, 0
        while have < tokens:
            wave = max(1, -(-(expected - len(found)) // BATCH))
            args = [(self.gens.name, kinds, shares, self.langs, f"skills:{self.seed}:{key}:{b + i}", "train", BATCH,
                     self.scramble) for i in range(wave)]
            b += wave
            for batch in (pool.map(_texts, args) if pool and wave > 1 else map(_texts, args)):
                encoded = self.tok.encode_batch([text for _, _, text in batch], add_special_tokens=False)
                for (kind, lang, text), enc in zip(batch, encoded):
                    rec = Record(lang, "skills", len(found), text, enc.ids, [], kind)
                    if have < tokens and rec.size + 1 <= self.context:
                        found.append(rec)
                        have += rec.size
                if have >= tokens:
                    break
            expected = len(found) + BATCH
        return found

    def rows_for(self, corpus_rows: int, epoch: int | None = None) -> int:
        """The skill rows an epoch adds to its corpus rows: `share` of all its
        rows, or what the plan gives the epoch."""
        if self.plan is not None:
            return self.plan.skill_rows(epoch)
        if self.share is None:
            raise ValueError("a stream sized by records needs its plan first (plan_run)")
        return round(corpus_rows * self.share / (1 - self.share))

    def parts_of(self, n: int, epoch: int) -> list[tuple[str, object, int, float | None]]:
        """(key, order, rows, where in the run) of each part of an epoch's `n`
        skill rows: one part without a plan, the plan's parts with one."""
        if self.plan is None:
            return [(str(epoch), epoch, n, None)]
        planned = self.plan.parts(epoch)
        if sum(rows for rows, _ in planned) != n:
            raise ValueError(f"epoch {epoch} has {self.plan.skill_rows(epoch)} skill rows in the plan, not {n}")
        return [(f"{epoch}.{i}", f"{epoch}.{i}", rows, where) for i, (rows, where) in enumerate(planned)]

    def part(self, key: str, order, rows: int, where: float | None, kept: dict) -> torch.Tensor:
        """One part's rows of fresh records, drawn by the schedule's weights
        now (kept in `drawn`, so a resumed run draws them again), and the
        records they hold counted in `tally`."""
        with self._lock:
            if key not in self.drawn:
                self.drawn[key] = self.by_units(self.schedule.weights() if where is None
                                                else self.schedule.weights(where))
        if self.plan is None:
            recs = self.records(random.Random(f"skills:{self.seed}:{order}"), rows * (self.context - 1),
                                self.drawn[key])
        else:
            recs = self.batched(key, rows * (self.context - 1), self.drawn[key])
        args = (self.context, self.seed, order, self.tok if kept else None, kept or None)
        seqs, _ = packed(recs, args[0], self.eos, *args[1:])
        placed = rows_of(recs, *args)
        counts: dict[str, int] = {}
        for rec, row in zip(recs, placed):
            if 0 <= row < rows:
                counts[rec.type] = counts.get(rec.type, 0) + 1
        with self._lock:
            self.tally[key] = [rows, counts]
        return seqs[:rows]                   # tokens for that many full rows fill at least as many

    def rows(self, n: int, epoch: int, layouts: dict[str, float] | None = None) -> torch.Tensor:
        """`n` rows of fresh records for `epoch`, packed as the corpus's are
        (-1 where padded). With `layouts`, each record is read in a layout
        drawn as a corpus record's is, `plain` left out: a skill's text alone
        is its question without its answer. With a plan, the rows come in its
        parts, each drawn by the schedule's weights where it comes in the run.
        The records each part's rows hold are counted (`trained`)."""
        if n <= 0:
            return torch.zeros((0, self.context), dtype=torch.int32)
        kept = {k: v for k, v in (layouts or {}).items() if k != "plain" and v > 0}
        out = [self.part(key, order, rows, where, kept) for key, order, rows, where in self.parts_of(n, epoch)]
        return out[0] if len(out) == 1 else torch.cat(out)

    @property
    def lazy(self) -> bool:
        """Whether an epoch's skill rows are drawn as training reaches them
        (`due`) rather than when the epoch starts: for a schedule that follows
        the evaluations (`adaptive`), so each part takes its latest weights."""
        return self.plan is not None and getattr(self.schedule, "adaptive", False)

    def due(self, epoch: int, upto: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """(places in the epoch's rows, rows) of each part not drawn yet that
        starts before row `upto`: what a lazy epoch fills in before training
        reads it. The part after them is then drawn in a thread of its own
        while training reaches it, by the weights the schedule has then."""
        found = []
        pending = self.pending.get(epoch, [])
        while pending and int(pending[0][0][0]) < upto:
            places, spec, kept = pending.pop(0)
            ahead = self._ahead.pop(spec[0], None)
            found.append((places, ahead.result() if ahead is not None else self.part(*spec, kept)))
        if pending and pending[0][1][0] not in self._ahead:
            # the next part is drawn while training reaches it, by the weights of now: one part
            # earlier than drawing it on time, and no wait (the draws took a sixth of a short run)
            if self._drawer is None:
                import concurrent.futures
                self._drawer = concurrent.futures.ThreadPoolExecutor(1)
            places, spec, kept = pending[0]
            self._ahead[spec[0]] = self._drawer.submit(self.part, *spec, kept)
        return found

    def chat_rows(self, n: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
        """`n` rows of fresh skill records for the chat phase, each read in
        the chat layout with the mask of its assistant turns (the phase's
        loss), drawn by the schedule's weights as the main phase ends: what
        keeps the skills through the phase (rule 17). Also the records of
        each skill the rows hold."""
        empty = torch.zeros((0, self.context), dtype=torch.int32)
        if n <= 0:
            return empty, empty, {}
        self.drawn["chat"] = self.by_units(self.schedule.weights())
        recs = self.batched("chat", n * (self.context - 1), self.drawn["chat"])
        seqs, _, masks = packed(recs, self.context, self.eos, self.seed, "chat", self.tok, {"chat": 1.0},
                                answer_only=True)
        counts: dict[str, int] = {}
        for rec, row in zip(recs, rows_of(recs, self.context, self.seed, "chat", self.tok, {"chat": 1.0})):
            if 0 <= row < n:
                counts[rec.type] = counts.get(rec.type, 0) + 1
        return seqs[:n], masks[:n], dict(sorted(counts.items()))

    def mixed(self, seqs: torch.Tensor, epoch: int,
              layouts: dict[str, float] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """An epoch's corpus rows with its skill rows spread among them, at
        places drawn by the seed and the epoch, or where the plan puts them;
        and which rows are skills'."""
        if self.plan is not None:
            at = self.plan.at(epoch)
            n = int(at.sum())
            if len(seqs) != len(at) - n:
                raise ValueError(f"epoch {epoch} has {len(at) - n} corpus rows in the plan, not {len(seqs)}")
        else:
            n = self.rows_for(len(seqs))
            at = torch.zeros(len(seqs) + n, dtype=torch.bool)
            if n:
                at[random.Random(f"skills-at:{self.seed}:{epoch}").sample(range(len(at)), n)] = True
        out = torch.empty((len(at), seqs.shape[1]), dtype=seqs.dtype)
        out[~at] = seqs
        if self.lazy:
            # the skill rows stay empty until `due` draws them, part by part
            kept = {k: v for k, v in (layouts or {}).items() if k != "plain" and v > 0}
            out[at] = -1
            places = torch.nonzero(at).flatten()
            self.pending[epoch], start = [], 0
            for spec in (self.parts_of(n, epoch) if n else []):
                self.pending[epoch].append((places[start:start + spec[2]], spec, kept))
                start += spec[2]
        else:
            out[at] = self.rows(n, epoch, layouts)
        return out, at

    def trained(self, epoch: int, rows: int) -> dict:
        """The skill rows trained on and the records of each skill they held,
        once `rows` skill rows of `epoch` (from 0) are trained: the epochs
        before it whole, and the parts of this one in order (a part cut short
        counted in proportion)."""
        found = {k: 0.0 for k in self.kinds}
        done, left = 0, rows
        with self._lock:
            tally = dict(self.tally)
        parts = sorted(tally.items(), key=lambda kv: tuple(int(x) for x in kv[0].split(".")))
        for key, (n, counts) in parts:
            e = int(key.split(".")[0])
            if e > epoch:
                continue
            take = n
            if e == epoch:
                take = max(0, min(n, left))
                left -= take
            if take <= 0:
                continue
            done += take
            for kind, c in counts.items():
                found[kind] = found.get(kind, 0.0) + c * take / n
        return {"rows": done, "records": {k: round(v) for k, v in found.items()}}

    def seen(self, step: int, accuracy: dict[str, float], trained: dict | None = None) -> None:
        """An evaluation of the skills at `step`: each skill's first pass is
        noted, with the records of it trained on by then (`trained`), and
        the schedule told."""
        for kind, acc in accuracy.items():
            if acc is not None and acc >= THRESHOLD and kind not in self.passed:
                self.passed[kind] = step
                if trained is not None:
                    self.passed_records[kind] = trained["records"].get(kind, 0)
        with self._lock:                     # a part drawn ahead reads the weights meanwhile
            self.schedule.update(step, accuracy)

    def tests(self, n: int) -> dict[str, list[Record]]:
        """`n` held-out records of each skill, the same in every run on these
        languages: drawn by the skill's name alone, the languages in turn,
        each answer a whole block (`blocks`). A table of facts has no
        held-out problems and is tested on recall."""
        found = {}
        for kind in self.kinds:
            rng = random.Random(f"skills-test:{kind}")
            drawn = [self.draw(kind, rng, "test", self.langs[i % len(self.langs)]) for i in range(n)]
            encoded = self.tok.encode_batch([text for _, text, _ in drawn], add_special_tokens=False)
            recs = [blocks(Record(lang, "skills", i, text, enc.ids, [s for s, _ in enc.offsets], kind))
                    for i, ((lang, text, _), enc) in enumerate(zip(drawn, encoded))]
            found[kind] = [r for r in recs if r.size + 1 <= self.context]
        return found
