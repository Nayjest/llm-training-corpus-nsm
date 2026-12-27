"""Read the local civilization_books training index and measure the current BPE.

    python -m training.books training/configs/qwen3-s-books.toml
    python -m training.books training/configs/qwen3-s-books.toml --passages training/external/passages.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tomllib
import unicodedata
from array import array
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from training import common, data, tokenizer


def words(text: str) -> list[str]:
    return data.WORD.findall(unicodedata.normalize("NFC", text).casefold())


def chunks(tok, text: str, capacity: int):
    """Disjoint spans of one document. Cut before whitespace, carrying the
    unfinished span into the next buffer. Never split the bytes of a character."""
    if capacity < 1:
        raise ValueError("the context must fit text between two separators")
    start, window = 0, max(32768, 8 * capacity)
    while start < len(text):
        end = min(len(text), start + window)
        block = text[start:end]
        enc = tok.encode(block, add_special_tokens=False)
        offsets, ids = enc.offsets, enc.ids
        i = 0
        while len(ids) - i > capacity:
            stop = i + capacity
            while stop > i and not block[offsets[stop][0]].isspace():
                stop -= 1
            if stop == i:                       # a very long unbroken string
                stop = i + capacity
            while stop > i and offsets[stop][0] < offsets[stop - 1][1]:
                stop -= 1
            if stop == i:
                raise ValueError("one character exceeds the book chunk capacity")
            yield block[offsets[i][0]:offsets[stop][0]], ids[i:stop]
            i = stop
        if end == len(text):
            if i < len(ids):
                yield block[offsets[i][0]:], ids[i:]
            break
        if i:
            start += offsets[i][0]
        else:
            window *= 2


def inside(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"book path outside {root}: {name}")
    return path


@dataclass
class Books:
    train: list[data.Chunk]
    held: list[data.Chunk]
    questions: list[data.Record]
    meta: dict


def document(row, raw, tok, known, context, minimum, cache: Path):
    """Keep compact ids and counts, never pickled objects. A shared document
    still takes its book and language from the current manifest."""
    lang, doc, book = row["language"], row["document_id"], str(row["book_id"])
    if cache.exists():
        with np.load(cache) as z:
            ids = z["ids"]
            stats, spans = json.loads(str(z["index"]))
        return stats, [data.Chunk(lang, book, f"{doc}:{i}", array("I", ids[a:b].tobytes()), unseen, digest)
                       for i, a, b, unseen, digest in spans]
    text = raw.decode("utf-8-sig")
    if any(s in text for s in common.SPECIALS):
        raise ValueError(f"{doc}: a template token in book text")
    stats = dict(tokens=0, words=0, chunks=0)
    packed, spans, found = array("I"), [], []
    for i, (span, ids) in enumerate(chunks(tok, text, context - 2)):
        forms = words(span)
        stats["chunks"] += 1
        stats["tokens"] += len(ids)
        stats["words"] += len(forms)
        if len(ids) < minimum or not forms:
            continue
        unseen = sum(w not in known for w in forms) / len(forms)
        digest = hashlib.sha256(" ".join(span.split()).encode("utf-8")).hexdigest()
        found.append(data.Chunk(lang, book, f"{doc}:{i}", array("I", ids), unseen, digest))
        spans.append((i, len(packed), len(packed) + len(ids), unseen, digest))
        packed.extend(ids)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{os.getpid()}.npz")
    np.savez(tmp, ids=np.asarray(packed), index=json.dumps((stats, spans)))
    tmp.replace(cache)
    return stats, found


def load(cfg: dict, tok, context: int, nsm: dict[str, set[str]]) -> Books:
    """Only selected, eligible clean files. The split is independent of model,
    schedule, seed and manifest order. Equal passages always stay together."""
    root = Path(os.environ.get("NSM_BOOKS_ROOT", common.HERE / "external/books")).resolve()
    manifest = inside(root, cfg.get("manifest", "quality/training.jsonl"))
    portion = float(cfg.get("holdout", 0.02))
    minimum = int(cfg.get("min_tokens", 64))
    if not 0 < portion < 1 or not 1 <= minimum <= context - 2:
        raise ValueError("books.holdout must be in (0, 1) and min_tokens must fit the context")
    meta = {"manifest_sha256": common.sha256(manifest), "languages": {}, "holdout": portion, "min_tokens": minimum}
    base = hashlib.sha256(f"v1:{context}:{minimum}:{tok.to_str()}".encode())
    keys = {}
    for lang, known in nsm.items():
        h = base.copy()
        h.update("\n".join(sorted(known)).encode())
        keys[lang] = h.hexdigest()
    rows = sorted(common.read_jsonl(manifest), key=lambda r: r["document_id"])
    documents, reserved, usable = set(), set(), []
    for row in rows:
        lang, doc = row["language"], row["document_id"]
        if lang not in nsm:
            continue
        if row.get("selected_for_training") is not True or row.get("training_eligibility") != "eligible":
            raise ValueError(f"{doc}: expected the selected training manifest")
        if doc in documents:
            raise ValueError(f"duplicate document_id {doc}")
        documents.add(doc)
        raw = inside(root, row["clean_path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["clean_sha256"]:
            raise ValueError(f"{doc}: clean_sha256 mismatch")
        cache = common.CHECKPOINTS / "_books" / keys[lang] / (row["clean_sha256"] + ".npz")
        counts, doc_chunks = document(row, raw, tok, nsm[lang], context, minimum, cache)
        stats = meta["languages"].setdefault(lang, dict(documents=0, tokens=0, words=0, chunks=0, usable=0, held=0))
        stats["documents"] += 1
        for key, n in counts.items():
            stats[key] += n
        stats["usable"] += len(doc_chunks)
        if doc_chunks:
            count = max(1, round(portion * len(doc_chunks)))
            reserved.update(sorted(c.digest for c in doc_chunks)[:count])
            usable.extend(doc_chunks)

    train, held = [], []
    for c in usable:
        if c.digest in reserved:
            held.append(c)
            meta["languages"][c.lang]["held"] += 1
        else:
            train.append(c)
    if not held or set(nsm) != {c.lang for c in train}:
        raise ValueError("need held-out text and training chunks in every configured language")
    meta["books"] = len({c.book for c in usable})
    meta["held_sha256"] = hashlib.sha256("".join(c.digest for c in held).encode()).hexdigest()
    questions = []
    if cfg.get("questions"):
        path = common.HERE / cfg["questions"]
        meta["questions_sha256"] = common.sha256(path)
        questions = reading(common.read_jsonl(path), held, tok, context)
    return Books(train, held, questions, meta)


def reading(rows: list[dict], held: list[data.Chunk], tok, context: int) -> list[data.Record]:
    """One exact response per passage and question. Its close counts too."""
    by_key = {c.key: c for c in held}
    seen, counts, recs = set(), {}, []
    for i, row in enumerate(rows):
        c = by_key.get(row["chunk"])
        passage, q, answer = (row[k].strip() for k in ("passage", "question", "answer"))
        if c is None or not passage or passage not in tok.decode(list(c.ids)):
            raise ValueError(f"question {i + 1}: passage must come from the named held-out chunk")
        if not q or not answer or "\n" in q + answer or (passage, q) in seen:
            raise ValueError(f"question {i + 1}: expected a distinct question and a single-line answer")
        seen.add((passage, q))
        prompt = f"{passage}\n> {q}\n<"
        text = f"{prompt} {answer}"
        ids = tok.encode(text, add_special_tokens=False).ids
        prefix = tok.encode(prompt, add_special_tokens=False).ids
        if len(ids) + 2 > context or ids[:len(prefix)] != prefix:
            raise ValueError(f"question {i + 1}: shorten the passage or check the answer boundary")
        recs.append(data.Record(c.lang, "reading", i, text, ids, [], c.book, [(len(prefix), len(ids) + 1, 0)]))
        counts[c.book] = counts.get(c.book, 0) + 1
    if set(counts) != {c.book for c in held} or any(not 5 <= n <= 10 for n in counts.values()):
        raise ValueError("provide 5–10 questions for every book in the holdout")
    return recs


def tokenizer_name(cfg: dict, version: str) -> str:
    """Optionally pin the already published BPE for every arm, including none."""
    d = cfg["data"]
    pinned = cfg.get("books", {}).get("tokenizer_version")
    if pinned:
        return tokenizer.name_of(d["vocab"], pinned, d.get("names", True), tokenizer.digits_of(d.get("digits")))
    return tokenizer.for_data(d, version)


def measure(cfg: dict, passages: Path | None = None) -> dict:
    d, context = cfg["data"], cfg["model"]["context"]
    dataset = common.dataset(d["languages"], ["train"])
    name = tokenizer_name(cfg, dataset["version"])
    tok = tokenizer.load(name)
    vocabulary, costs = {}, {}
    for lang in d["languages"]:
        vocabulary[lang] = set()
        tokens = forms = dropped = 0
        texts = common.records(lang, "train")
        for r in texts:
            ws = words(r)
            vocabulary[lang].update(ws)
            n = len(tok.encode(r, add_special_tokens=False).ids)
            if n + 2 > context:
                dropped += 1
            else:
                tokens += n
                forms += len(ws)
        costs[lang] = dict(nsm_tokens_per_word=tokens / forms, records=len(texts), dropped=dropped,
                           mean_length=tokens / (len(texts) - dropped))
    corpus = load(cfg["books"], tok, context, vocabulary)
    for lang, stats in corpus.meta["languages"].items():
        cost = stats["tokens"] / stats["words"]
        stats.update(costs[lang], book_tokens_per_word=cost, ratio=cost / costs[lang]["nsm_tokens_per_word"],
                     usable_share=stats["usable"] / stats["chunks"])
    if passages:
        with passages.open("x", encoding="utf-8", newline="\n") as out:
            for c in corpus.held:
                print(json.dumps(dict(chunk=c.key, book=c.book, language=c.lang, passage=tok.decode(list(c.ids))),
                                 ensure_ascii=False), file=out)
    return dict(dataset=dataset, tokenizer=name, context=context, **corpus.meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--passages", type=Path)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    measured = measure(tomllib.loads(a.config.read_text(encoding="utf-8")), a.passages)
    if a.out:
        common.write_json(a.out, measured)
    print(json.dumps(measured, indent=2))


if __name__ == "__main__":
    main()
