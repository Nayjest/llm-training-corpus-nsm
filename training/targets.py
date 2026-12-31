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
from training.common import END, ROLE_TOKENS, targets_config

DECISION = 1                    # the code of a decision token; soft targets are 2 + their node
LAYOUTS = ("corpus", "chat", "plain")
SPAN = 16                       # the most tokens of a span with a soft target
CODES_VERSION = 1               # of the codes files: raise it when `_codes` places targets otherwise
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

# A run without a pool trains on the release's train split and reads its marks from the
# one-fold pool, whose train holds that split first and the stories its draw left out after.
MARKS_POOL = 1


def marks_pool(cfg: dict) -> int:
    """The pool whose marks a config's targets read: its own, else MARKS_POOL; 0 without targets."""
    if not config(cfg):
        return 0
    return int(cfg["data"].get("pool") or 0) or MARKS_POOL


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

    def __init__(self, cfg: dict, tok, marks: dict[str, tuple[list, dict]], shas: dict[str, str] | None = None):
        t = config(cfg)
        self.soft, self.weight = t.get("soft", False), t.get("decision_weight", 0.0)
        self.tok = tok
        self.id_bits = max(13, (tok.get_vocab_size() - 1).bit_length())
        self.most = (1 << (31 - self.id_bits)) - 1
        self.marks = marks
        self.shas = shas or {}            # each language's marks file, by its sha256
        self.tries: dict[tuple[str, int, bool], dict] = {}
        self.node_of: dict[tuple, int] = {}
        self.dists: list[tuple[np.ndarray, np.ndarray]] = []
        self.stats: Counter = Counter()
        self._device = None
        # the loss mass the decision tokens carry (Σ w on them, Σ w), on the GPU:
        # since the last `share`, and over each phase of the run
        self.phase = "main"
        self.window = None
        self.mass: dict[str, list[float]] = {}

    # the codes of a record --------------------------------------------------
    def prepare(self, recs, cache: Path | None = None) -> dict:
        """Each record's codes in each layout, kept in its cache: read from a
        language's codes file in `cache` (a pool's folder) where it has them,
        else worked out and written there. A file holds every code, of soft
        targets and decisions both, and a run keeps those its config asks
        for. Counts of what was placed and what was left out."""
        langs: dict[str, list] = {}
        for rec in recs:
            langs.setdefault(rec.lang, []).append(rec)
        for lang, these in langs.items():
            path = self.codes_file(cache, lang) if cache else None
            table = read_codes(path) if path and path.exists() else None
            if table is not None and any(key(r.text) not in table["codes"] for r in these
                                         if key(r.text) in self.marks[lang][1]):
                table = None                       # records it was not worked out for
            if table is None:
                table = self._worked_out(these)
                if path:
                    write_codes(path, table)
            self._apply(table, these)
        return dict(self.stats)

    def codes_file(self, cache: Path, lang: str) -> Path:
        """Where a language's codes are kept for this tokenizer and these marks."""
        h = hashlib.sha256(self.tok.to_str().encode("utf-8"))
        h.update(self.shas.get(lang, "").encode())
        return cache / lang / f"codes-v{CODES_VERSION}-{h.hexdigest()[:16]}.npz"

    def _worked_out(self, recs) -> dict:
        """The codes of one language's records, with a registry of its own:
        {"codes": key → layout → (positions, codes), "dists": [...], "stats": {...}}."""
        node_of, dists, stats = self.node_of, self.dists, self.stats
        self.node_of, self.dists, self.stats = {}, [], Counter()
        try:
            for layout in LAYOUTS:
                todo = []
                for rec in recs:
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
            table: dict = {}
            for rec in recs:
                k = key(rec.text)
                if k not in self.marks.get(rec.lang, ([], {}))[1]:
                    continue
                by = {}
                for layout in LAYOUTS:
                    got = rec.cache.pop(("codes", layout), (None, None))
                    by[layout] = got
                for layout in LAYOUTS:
                    if by[layout][0] is not None and isinstance(by[layout][0], str):
                        by[layout] = by["corpus"]
                table[k] = by
            return {"codes": table, "dists": self.dists, "stats": dict(self.stats)}
        finally:
            self.node_of, self.dists, self.stats = node_of, dists, stats

    def _apply(self, table: dict, recs) -> None:
        """A language's codes onto its records: its distributions after those
        of the languages before it, and only the targets the config asks for."""
        offset = len(self.dists)
        self.dists += table["dists"]
        self.stats.update(table["stats"])
        for rec in recs:
            by = table["codes"].get(key(rec.text))
            if by is None:
                continue
            for layout in LAYOUTS:
                k, c = by[layout]
                if k is None:
                    continue
                keep = ((c >= 2) & self.soft) | ((c == DECISION) & bool(self.weight))
                if keep.any():
                    c = np.where(c >= 2, c + offset, c)
                    rec.cache[("codes", layout)] = (k[keep], c[keep])
        if len(self.dists) + 2 > self.most:
            raise SystemExit(f"{len(self.dists):,} soft-target distributions: more than the "
                             f"{self.most:,} codes the ids have room for")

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
                if line not in lines:
                    continue
                start, cut = lines[line]
                s = start + at - cut
                if at < cut or text[s:s + len(said)] != said:
                    self.stats["free unplaced"] += 1
                    continue
                self._soft(pos, offsets, ends, ids, s, s + len(said), said, rec.lang, table)
            elif 0 <= answer < len(answers):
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
            pos[k] = self._node(lang, table, space, tuple(own[:n]), node)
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

    def _node(self, lang: str, table: int, space: bool, prefix: tuple, node) -> int:
        k = (lang, table, space, prefix)
        if k not in self.node_of:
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
            decided = codes == DECISION
            nll = torch.where(decided, nll * self.weight, nll)
            d = decided.sum().to(torch.float64) * self.weight
            here = torch.stack([d, d + (~decided).sum().to(torch.float64)])
            self.window = here if self.window is None else self.window + here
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

    def share(self) -> float | None:
        """The share of the loss mass the decision tokens carried since the
        last call (Σ w on them ÷ Σ w), read back from the GPU; and added to
        the phase's sums."""
        if self.window is None:
            return None
        d, total = self.window.tolist()
        self.window = None
        sums = self.mass.setdefault(self.phase, [0.0, 0.0])
        sums[0] += d
        sums[1] += total
        return d / total if total else 0.0

    def meta(self) -> dict:
        out = {"soft": self.soft, "decision_weight": self.weight, "nodes": len(self.dists),
               "placed": dict(sorted(self.stats.items()))}
        if self.mass:
            out["decision_share"] = {k: round(d / t, 5) if t else 0.0 for k, (d, t) in self.mass.items()}
        return out


def write_codes(path: Path, table: dict) -> None:
    """A language's codes as one npz: the records' keys, each layout's
    positions and codes by record, the distributions, the counts."""
    keys = sorted(table["codes"])
    arrays = {"keys": np.array(keys, dtype="<U16"),
              "stats": np.array(json.dumps(table["stats"], sort_keys=True))}
    for layout in LAYOUTS:
        parts = [table["codes"][k][layout] for k in keys]
        lens = [0 if p[0] is None else len(p[0]) for p in parts]
        arrays[f"off_{layout}"] = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        arrays[f"pos_{layout}"] = np.concatenate([p[0] for p in parts if p[0] is not None] or [np.zeros(0)]).astype(np.int32)
        arrays[f"code_{layout}"] = np.concatenate([p[1] for p in parts if p[1] is not None] or [np.zeros(0)]).astype(np.int32)
    lengths = [len(t) for t, _ in table["dists"]]
    arrays["node_ptr"] = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    arrays["node_ids"] = np.concatenate([t for t, _ in table["dists"]] or [np.zeros(0)]).astype(np.int32)
    arrays["node_probs"] = np.concatenate([p for _, p in table["dists"]] or [np.zeros(0)]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def read_codes(path: Path) -> dict | None:
    """`write_codes` back, or None where the file cannot be read."""
    try:
        z = np.load(path)
        keys = z["keys"].tolist()
        codes: dict = {k: {} for k in keys}
        for layout in LAYOUTS:
            off, pos, code = z[f"off_{layout}"], z[f"pos_{layout}"], z[f"code_{layout}"]
            for i, k in enumerate(keys):
                a, b = int(off[i]), int(off[i + 1])
                codes[k][layout] = (pos[a:b].astype(np.int64), code[a:b].astype(np.int64)) if b > a else (None, None)
        ptr, ids, probs = z["node_ptr"], z["node_ids"], z["node_probs"]
        dists = [(ids[ptr[i]:ptr[i + 1]].astype(np.int64), probs[ptr[i]:ptr[i + 1]]) for i in range(len(ptr) - 1)]
        return {"codes": codes, "dists": dists, "stats": json.loads(str(z["stats"]))}
    except Exception:
        return None


def ensure_codes(cfg: dict, version: str, k: int) -> None:
    """A config's codes files in its pool, worked out here where missing,
    so a machine that trains it reads them instead (`training.cloud`)."""
    from training import data, pool, tokenizer
    if not config(cfg):
        return
    tok = tokenizer.load(tokenizer.for_config(cfg, version))
    folder = pool.folder(version, k)
    langs = cfg["data"]["languages"]
    t = load(cfg, tok, folder, langs)
    for lang in langs:
        if t.codes_file(folder, lang).exists():
            continue
        texts, kinds = pool.records(version, k, lang)
        extra = [text for text, _ in more_pretend(cfg, lang)]
        kinds = {**kinds, **{text.strip("\n"): "pretend" for text in extra}}
        recs = data.fitting(data.encode(tok, lang, "train", kinds, texts + extra), cfg["model"]["context"])
        print(f"targets: the codes of {lang}", flush=True)
        t.prepare(recs, folder)


def more_pretend(cfg: dict, lang: str) -> list[tuple[str, list]]:
    """The extra pretend records a config reads (`[data] pretend_per`), each with the
    rows of its contrast answers' marks, as a marks file holds them: so a run that
    weights the decision tokens weights theirs too."""
    from nsm.core import pretend
    from nsm.core.realize import Language
    per = int(cfg["data"].get("pretend_per") or 0)
    if not per:
        return []
    language = Language.load(lang)
    if not language.pretend:
        return []
    out = []
    for r in pretend.more(per):
        text = "\n".join(pretend.lines(language, r))
        rows = [[m.role, m.family, m.line, m.at, m.text, -1, m.answer, m.shortcut]
                for m in pretend.marks(language, r, text) if m.role == "answer"]
        out.append((text, rows))
    return out


def load(cfg: dict, tok, folder: Path, langs: list[str]) -> Targets | None:
    """A run's targets from a pool's marks, or None where the config asks none."""
    if not config(cfg):
        return None
    marks, shas = {}, {}
    for lang in langs:
        path = folder / lang / "marks.json.gz"
        if not path.exists():
            raise SystemExit(f"{path}: no marks; draw them with python -m training.pool K --marks")
        marks[lang] = read(path)
        shas[lang] = hashlib.sha256(path.read_bytes()).hexdigest()
        extra = more_pretend(cfg, lang)
        if extra:                     # the run's extra pretend records, with marks of their own
            marks[lang][1].update((key(text), rows) for text, rows in extra)
            shas[lang] = hashlib.sha256((shas[lang] + f"+pretend_per={cfg['data']['pretend_per']}").encode()).hexdigest()
    return Targets(cfg, tok, marks, shas)
