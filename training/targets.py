"""What the generator knows of a record, as training targets
(docs/proposals/generator-targets.md): soft targets where the text draws
something, and a heavier loss on the token where a contrast answer parts
from what a shortcut would answer.

A config turns them on:

    [targets]
    soft = true               # the generator's distribution where a name or a value is drawn
    decision_weight = 64.0    # the decision token of a contrast answer counts 64 times

The marks come from the generator (`nsm.core.corpus.Mark`), drawn with the
pool (`training.pool.ensure_marks`, `marks.json.gz` beside each language's
`train.txt`) and found by each record's text. `prepare` works out, for each
record and each layout it may be read in (corpus, chat, plain), which of
its tokens carry a target and which: code 1 for a decision token, 2 + n for
the n-th distribution of `nodes`. The code rides in the high bits of the
token's id through packing (`data.packed` adds it), so the rows keep it
however they are mixed with skill, book and instruction rows; `split` takes
it out again before the model reads the ids, and `loss` reads it.

A free span's k-th token is trained on the alternatives' distribution of
the next token, given the span's own first k − 1 tokens: the trie of the
alternatives' tokens, as FAGI's `soft_rows` builds it. A token where the
alternatives do not branch has its own token as the whole distribution, so
it keeps its hard target. The byte-level pre-tokenizer cuts words on their
own, so a name's tokens are those of its own text, with or without the
space before it.

The loss is FAGI's: the sum of weight × loss over the targets, divided by
their number; at a soft position the loss is −Σ p log q.
"""

from __future__ import annotations

import functools
import gzip
import hashlib
import json
from bisect import bisect_right
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nsm.chat import _turns
from nsm.chat import system_lines_for as _system_lines
from training.common import END, ROLE_TOKENS, targets_config, targets_suffix

DECISION = 1                    # the code of a decision token; soft targets are 2 + their node
LAYOUTS = ("corpus", "chat", "plain")
SPAN = 16                       # the most tokens of a span with a soft target
system_lines_for = functools.cache(_system_lines)


def key(text: str) -> str:
    """A record's key in a marks file: its text, hashed."""
    return hashlib.sha1(text.strip("\n").encode("utf-8")).hexdigest()[:16]


def write(path: Path, items) -> dict:
    """The marks of `items` (nsm Items) as a marks file: each record's
    marks by `key`, the alternatives once each in `tables`. Returns
    counts by family."""
    tables: dict = {}
    by_id: dict[int, int] = {}       # the names' alternatives are one tuple each: hashed once
    kept = []                        # and kept, so their ids stay their own
    records: dict[str, list] = {}
    counts: Counter = Counter()
    for item in items:
        if not item.marks:
            continue
        rows = []
        for m in item.marks:
            table = -1
            if m.alts:
                table = by_id.get(id(m.alts), -1)
                if table < 0:
                    table = by_id[id(m.alts)] = tables.setdefault(m.alts, len(tables))
                    kept.append(m.alts)
            rows.append([m.role, m.family, m.line, m.at, m.text, table, m.answer, m.shortcut])
            counts[m.family] += 1
        records[key(item.text)] = rows
    body = {"version": 1, "tables": [[list(a) for a in alts] for alts in tables],
            "records": records}
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(body, f, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return dict(sorted(counts.items()))


def read(path: Path) -> tuple[list, dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        body = json.load(f)
    if body.get("version") != 1:
        raise ValueError(f"{path}: marks of another version")
    return body["tables"], body["records"]


config = targets_config
suffix = targets_suffix


# --- where a record's lines stand in each layout ------------------------------

def layout_lines(text: str, layout: str, lang: str) -> tuple[str, dict[int, tuple[int, int]]] | None:
    """The text a layout reads (as `data.variant` encodes it), and for each
    record line it holds: where the line's words begin in that text and
    how many characters of the line ("> ", "< ") it leaves out. None where
    the layout reads the record as `corpus` (a chat with no answer)."""
    lines = text.split("\n")
    if layout == "corpus":
        out, at = {}, 0
        for i, line in enumerate(lines):
            out[i] = (at, 0)
            at += len(line) + 1
        return text, out
    if layout == "plain":
        kept = [i for i, line in enumerate(lines) if not line.startswith(("> ", "< "))]
        if not kept:
            return "", {}
        out, at = {}, 0
        for i in kept:
            out[i] = (at, 0)
            at += len(lines[i]) + 1
        return "\n".join(lines[i] for i in kept), out
    body = text.rstrip("\n").split("\n")
    first = 1 if body and body[0] in system_lines_for(lang) else 0
    messages = [{"role": "system", "content": body[0]}] if first else []
    messages += _turns(body[first:])
    if not any(m["role"] == "assistant" for m in messages):
        return None
    # each message's lines, in record order: a system line, a run of user
    # lines, one answer line
    out, parts, at, i = {}, [], 0, 0
    for m in messages:
        head = f"{ROLE_TOKENS[m['role']]}\n"
        parts.append(head)
        at += len(head)
        n = 1 if m["role"] in ("system", "assistant") else m["content"].count("\n") + 1
        for line in body[i:i + n]:
            cut = 2 if m["role"] != "system" and line.startswith(("> ", "< ")) else 0
            out[i] = (at, cut)
            at += len(line) - cut + 1
            i += 1
        at -= 1
        parts.append(m["content"])
        parts.append(f"{END}\n")
        at += len(END) + 1
    return "".join(parts), out


def _read_as(rec, layout: str) -> str:
    """The text `data.variant` encodes for a record in a layout."""
    from nsm.chat import messages_of
    from training import data
    if layout == "corpus":
        return rec.text
    if layout == "plain":
        return data.plain_of(rec.text) if any(not l.startswith(("> ", "< ")) for l in rec.text.split("\n")) else ""
    return data.chat_layout_text(messages_of(rec.text, system_lines_for(rec.lang)))[0]


# --- the targets ---------------------------------------------------------------

class Targets:
    """The targets of a run: the marks of its languages, the tries of
    their alternatives, and each prepared record's codes by layout."""

    def __init__(self, cfg: dict, tok, marks: dict[str, tuple[list, dict]]):
        t = config(cfg)
        self.soft, self.weight = t.get("soft", False), t.get("decision_weight", 0.0)
        self.tok = tok
        self.id_bits = max(13, (tok.get_vocab_size() - 1).bit_length())
        self.most = (1 << (31 - self.id_bits)) - 1
        self.marks = marks
        self.tries: dict[tuple[str, int, bool], dict] = {}
        self.node_of: dict[tuple, int] = {}
        self.dists: list[tuple[np.ndarray, np.ndarray]] = []
        self.stats: Counter = Counter()
        self._device = None

    # the codes of a record --------------------------------------------------
    def prepare(self, recs) -> dict:
        """Each record's codes in each layout, kept in its cache; counts of
        what was placed and what was left out."""
        for layout in LAYOUTS:
            todo = []
            for rec in recs:
                if ("codes", layout) in rec.cache:
                    continue
                found = self.marks.get(rec.lang, ([], {}))[1].get(key(rec.text))
                if not found:
                    continue
                mapped = layout_lines(rec.text, layout, rec.lang)
                if mapped is None:
                    rec.cache[("codes", layout)] = ("corpus", None)
                    continue
                if mapped[0] != _read_as(rec, layout):
                    self.stats[f"{layout} text differs"] += 1
                    continue
                todo.append((rec, found, *mapped))
            for start in range(0, len(todo), 8192):
                part = todo[start:start + 8192]
                encoded = self.tok.encode_batch([t for _, _, t, _ in part], add_special_tokens=False)
                for (rec, found, text, lines), enc in zip(part, encoded):
                    rec.cache[("codes", layout)] = self._codes(rec, found, text, lines, enc)
        for rec in recs:
            for layout in LAYOUTS:
                got = rec.cache.get(("codes", layout))
                if got is not None and isinstance(got[0], str):
                    rec.cache[("codes", layout)] = rec.cache.get(("codes", "corpus"), (None, None))
        return dict(self.stats)

    def codes(self, rec, layout: str):
        """(positions, codes) of a record read in `layout`, or None."""
        got = rec.cache.get(("codes", layout))
        return got if got is not None and got[0] is not None and not isinstance(got[0], str) else None

    def _codes(self, rec, found, text: str, lines: dict, enc):
        offsets, ids = enc.offsets, enc.ids
        ends = [b for _, b in offsets]
        record_lines = rec.text.split("\n")
        answers = [i for i, line in enumerate(record_lines) if line.startswith("< ")]
        pos: dict[int, int] = {}
        for role, family, line, at, said, table, answer, shortcut in found:
            if role == "free":
                if not self.soft or line not in lines:
                    continue
                start, cut = lines[line]
                s = start + at - cut
                if at < cut or text[s:s + len(said)] != said:
                    self.stats["free unplaced"] += 1
                    continue
                self._soft(pos, offsets, ends, ids, s, s + len(said), said, rec.lang, table)
            elif self.weight and 0 <= answer < len(answers):
                n = answers[answer]
                if n not in lines:
                    continue                          # plain: no answers
                start, cut = lines[n]
                start += 2 - cut                      # the answer's words, after "< "
                content = record_lines[n][2:]
                c = 0
                while c < min(len(content), len(shortcut)) and content[c] == shortcut[c]:
                    c += 1
                c = min(c, len(content) - 1)
                at_char = start + c
                k = bisect_right(ends, at_char)          # the first token that ends past it
                if k >= len(offsets) or offsets[k][0] > at_char + 1:
                    self.stats["answer unplaced"] += 1
                    continue
                if pos.get(k, 0) == 0:
                    pos[k] = DECISION
                    self.stats[f"decision {family}"] += 1
        if not pos:
            return (None, None)
        k = np.fromiter(pos.keys(), dtype=np.int64, count=len(pos))
        return k, np.fromiter(pos.values(), dtype=np.int64, count=len(pos))

    def _soft(self, pos: dict, offsets, ends, ids, s: int, e: int, said: str, lang: str, table: int) -> None:
        first = bisect_right(ends, s)
        span = []
        for k in range(first, len(offsets)):
            if offsets[k][0] >= e:
                break
            span.append(k)
        if not span or offsets[span[0]][0] not in (s, s - 1) or offsets[span[-1]][1] != e:
            self.stats["free unaligned"] += 1
            return
        own = [ids[k] for k in span]
        for space in (True, False):
            trie = self._trie(lang, table, space)
            if trie is not None and trie["own"].get(said) == tuple(own):
                break
        else:
            self.stats["free untokenized"] += 1
            return
        for n, k in enumerate(span[:SPAN]):
            node = trie["nodes"].get(tuple(own[:n]))
            if node is None or own[n] not in node[2]:
                self.stats["free off trie"] += 1
                return
            if len(node[0]) < 2:
                continue                              # one way on: the hard target is the soft one
            code = self._node(lang, table, space, tuple(own[:n]), node)
            if code is None:
                self.stats["free past codes"] += 1
                return
            pos[k] = code
        self.stats["free placed"] += 1

    def _trie(self, lang: str, table: int, space: bool) -> dict | None:
        k = (lang, table, space)
        if k not in self.tries:
            alts = self.marks[lang][0][table]
            forms = [(" " + f) if space else f for f, _ in alts]
            enc = self.tok.encode_batch(forms, add_special_tokens=False)
            by: dict[tuple, Counter] = {}
            own = {}
            for (form, p), e in zip(alts, enc):
                seq = tuple(e.ids)
                own[form] = seq
                for n in range(min(len(seq), SPAN)):
                    by.setdefault(seq[:n], Counter())[seq[n]] += p
            nodes = {}
            for prefix, nxt in by.items():
                total = sum(nxt.values())
                tokens = np.array(sorted(nxt), dtype=np.int64)
                nodes[prefix] = (tokens, np.array([nxt[t] / total for t in tokens], dtype=np.float32),
                                 set(nxt))
            self.tries[k] = {"own": own, "nodes": nodes}
        return self.tries[k]

    def _node(self, lang: str, table: int, space: bool, prefix: tuple, node) -> int | None:
        k = (lang, table, space, prefix)
        if k not in self.node_of:
            if len(self.dists) + 2 > self.most:
                return None
            self.node_of[k] = len(self.dists)
            self.dists.append((node[0], node[1]))
        return 2 + self.node_of[k]

    # the codes in the ids ---------------------------------------------------
    def add(self, tokens: np.ndarray, offset: int, rec, layout: str) -> None:
        """Write a record's codes into its tokens' ids, at `offset`."""
        got = self.codes(rec, layout)
        if got is not None:
            k, c = got
            tokens[offset + k] += (c << self.id_bits).astype(tokens.dtype)

    def split(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Ids without their codes (padding stays -1), and the codes."""
        held = batch >= 0
        codes = torch.where(held, batch >> self.id_bits, torch.zeros_like(batch))
        ids = torch.where(held, batch & ((1 << self.id_bits) - 1), batch)
        return ids, codes

    def _tables(self, device):
        if self._device is None or self._device[0] != device:
            lengths = [len(t) for t, _ in self.dists]
            ptr = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
            ids = np.concatenate([t for t, _ in self.dists]) if self.dists else np.zeros(0, np.int64)
            probs = np.concatenate([p for _, p in self.dists]) if self.dists else np.zeros(0, np.float32)
            self._device = (device, torch.from_numpy(ptr).to(device), torch.from_numpy(ids).to(device),
                            torch.from_numpy(probs).to(device))
        return self._device[1:]

    def loss(self, logits: torch.Tensor, labels: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        """The mean over the targets of weight × loss: the decision tokens
        weighted, the soft positions trained on their distributions."""
        nll = F.cross_entropy(logits, labels, reduction="none")
        if self.weight:
            nll = torch.where(codes == DECISION, nll * self.weight, nll)
        if self.soft and self.dists:
            sel = (codes >= 2).nonzero().squeeze(1)
            if sel.numel():
                ptr, ids, probs = self._tables(logits.device)
                node = codes[sel] - 2
                lo, n = ptr[node], ptr[node + 1] - ptr[node]
                row = torch.repeat_interleave(torch.arange(len(sel), device=logits.device), n)
                first = torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
                flat = torch.repeat_interleave(lo, n) + torch.arange(int(n.sum()), device=logits.device) - first
                target = torch.zeros(len(sel), logits.shape[1], device=logits.device, dtype=logits.dtype)
                target[row, ids[flat]] = probs[flat].to(logits.dtype)
                soft = -(target * logits[sel].log_softmax(-1)).sum(-1)
                nll = nll.index_copy(0, sel, soft)
        return nll.sum() / max(1, nll.numel())

    def meta(self) -> dict:
        return {"soft": self.soft, "decision_weight": self.weight, "nodes": len(self.dists),
                "placed": dict(sorted(self.stats.items()))}


def load(cfg: dict, tok, folder: Path, langs: list[str]) -> Targets | None:
    """A run's targets from a pool's marks, or None where the config asks none."""
    if not config(cfg):
        return None
    marks = {}
    for lang in langs:
        path = folder / lang / "marks.json.gz"
        if not path.exists():
            raise SystemExit(f"{path}: no marks; `[targets]` needs `[data] pool` and its marks "
                             f"(python -m training.pool K --marks)")
        marks[lang] = read(path)
    return Targets(cfg, tok, marks)
