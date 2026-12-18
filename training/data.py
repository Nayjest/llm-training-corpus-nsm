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

A config's `[skills]` adds the skill stream (`SkillStream`, at the end
of this file): records of the symbolic skills, drawn fresh by their
generators while training, packed into rows of their own and spread
through each epoch at a share of its rows. A record whose problem is
held out (`is_test`) never enters training; held-out records test each
skill (`SkillStream.tests`, scored by `evaluate.skills`).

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

import dataclasses
import hashlib
import json
import random
import re
import zlib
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
# How often each skill comes is a schedule's choice (`SCHEDULES`). Only
# `uniform` exists: in catalogue C3 (F17) schedules that take data off
# mastered skills forget a third of them, and none ends above it. A schedule
# added here never takes a mastered skill below its uniform share.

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

    def draw(self, kind: str, rng: random.Random, lang: str, split: str) -> tuple[str, str]:
        """(text, canonical key) of one record of `kind` in `lang` on `split`."""
        if self.streams:
            sample = self.module.draw(kind, rng, lang, split)
            return sample.text, sample.key
        fact = kind in self.facts
        for _ in range(10_000):
            problem = self._problem(kind, rng)
            key = canonical_key(dataclasses.asdict(problem))
            if fact or is_test(key) == (split == "test"):
                return self._text(problem, lang), key
        raise RuntimeError(f"{kind}: no {split} problem in 10,000 draws")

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


class Uniform:
    """Every skill an equal share of the stream, from the first step to the last."""

    name = "uniform"

    def __init__(self, kinds: tuple[str, ...], state: dict | None = None):
        self.kinds = kinds

    def weights(self) -> dict[str, float]:
        """The share of each skill in the records drawn next."""
        return {k: 1.0 / len(self.kinds) for k in self.kinds}

    def update(self, step: int, accuracy: dict[str, float]) -> None:
        """After each evaluation of the skills: each one's share of its
        held-out records exactly right, at `step`. A gated schedule moves
        a skill that passed to replay here; a progress schedule keeps
        each skill's rise."""

    def state(self) -> dict:
        """What a resumed run needs to go on as this one would."""
        return {}


SCHEDULES = {"uniform": Uniform}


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
    corpus's rows (`mixed`): `share` of the epoch's rows in all. The
    schedule decides how often each skill comes, asked once an epoch; a
    record's language is drawn from `langs` in equal shares.

    `generators` names the source of the skills (`GENERATORS`), `kinds`
    the skills it draws (all of them by default), `state` what `state()`
    gave a run that is resumed."""

    def __init__(self, tok: Tokenizer, langs, context: int, eos: int, seed: int, share: float,
                 schedule: str = "uniform", generators: str = "symbolic", kinds=None,
                 state: dict | None = None):
        if not 0 < share < 1:
            raise ValueError(f"skills.share is a share of the rows, above 0 and below 1: {share}")
        if schedule not in SCHEDULES:
            raise ValueError(f"skills.schedule is one of {sorted(SCHEDULES)}: {schedule!r}")
        if generators not in GENERATORS:
            raise ValueError(f"skills.generators is one of {sorted(GENERATORS)}: {generators!r}")
        self.gens = GENERATORS[generators]()
        self.kinds = tuple(kinds or self.gens.kinds)
        unknown = set(self.kinds) - set(self.gens.kinds)
        if unknown:
            raise ValueError(f"skills.kinds names no kind of {generators}: {sorted(unknown)}")
        self.tok, self.langs, self.context, self.eos = tok, list(langs), context, eos
        self.seed, self.share = seed, share
        self.facts = frozenset(self.gens.facts) & set(self.kinds)
        state = state or {}
        self.schedule = SCHEDULES[schedule](self.kinds, state.get("schedule"))
        self.passed: dict[str, int] = dict(state.get("passed", {}))   # kind → step it first passed
        self.drawn: dict[str, dict] = dict(state.get("drawn", {}))    # epoch → the weights it drew by

    def state(self) -> dict:
        return {"schedule": self.schedule.state(), "passed": self.passed, "drawn": self.drawn}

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

    def rows_for(self, corpus_rows: int) -> int:
        """The skill rows an epoch adds to its corpus rows: `share` of all its rows."""
        return round(corpus_rows * self.share / (1 - self.share))

    def rows(self, n: int, epoch: int, layouts: dict[str, float] | None = None) -> torch.Tensor:
        """`n` rows of fresh records for `epoch`, packed as the corpus's are
        (-1 where padded). With `layouts`, each record is read in a layout
        drawn as a corpus record's is, `plain` left out: a skill's text alone
        is its question without its answer."""
        if n <= 0:
            return torch.zeros((0, self.context), dtype=torch.int32)
        key = str(epoch)
        if key not in self.drawn:
            self.drawn[key] = self.schedule.weights()
        recs = self.records(random.Random(f"skills:{self.seed}:{epoch}"), n * (self.context - 1),
                            self.drawn[key])
        kept = {k: v for k, v in (layouts or {}).items() if k != "plain" and v > 0}
        seqs, _ = packed(recs, self.context, self.eos, self.seed, epoch,
                         self.tok if kept else None, kept or None)
        return seqs[:n]                # tokens for n full rows fill at least n rows

    def mixed(self, seqs: torch.Tensor, epoch: int,
              layouts: dict[str, float] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """An epoch's corpus rows with its skill rows spread among them, at
        places drawn by the seed and the epoch; and which rows are skills'."""
        n = self.rows_for(len(seqs))
        total = len(seqs) + n
        at = torch.zeros(total, dtype=torch.bool)
        if n:
            at[random.Random(f"skills-at:{self.seed}:{epoch}").sample(range(total), n)] = True
        out = torch.empty((total, seqs.shape[1]), dtype=seqs.dtype)
        out[~at] = seqs
        out[at] = self.rows(n, epoch, layouts)
        return out, at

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

    def seen(self, step: int, accuracy: dict[str, float]) -> None:
        """An evaluation of the skills at `step`: each skill's first pass is
        noted, and the schedule told."""
        for kind, acc in accuracy.items():
            if acc is not None and acc >= THRESHOLD and kind not in self.passed:
                self.passed[kind] = step
        self.schedule.update(step, accuracy)
