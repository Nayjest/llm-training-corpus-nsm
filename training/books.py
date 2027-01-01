"""Read the bundled civilization_books training index and measure the current BPE.

    python -m training.books training/configs/s-books.toml
    python -m training.books training/configs/s-books.toml --passages training/external/passages.jsonl
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import tomllib
import unicodedata
from array import array
from collections import Counter
from dataclasses import dataclass, field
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
    asked: list[data.Record] = field(default_factory=list)   # `question_tests`
    asked_short: list[data.Record] = field(default_factory=list)   # the same at `question_chars`


def question_tests(held: list[data.Chunk], tok, context: int, per_lang: int,
                   chars: int | None = None) -> list[data.Record]:
    """Held-out passages asked the questions of `book_questions`, one a
    record, each form of each of `per_lang` passages a language; the
    other passage of a word question comes from another held-out work.
    The excerpt is `chars` long, or 0.7 of the passage."""
    from training import book_questions
    recs = []
    for lang in sorted({c.lang for c in held} & set(book_questions.wordings())):
        mine = sorted((c for c in held if c.lang == lang), key=lambda c: c.key)
        rng = random.Random(f"question-tests:{lang}")
        for c in rng.sample(mine, min(per_lang, len(mine))):
            text = tok.decode(list(c.ids))
            other = tok.decode(list(rng.choice([x for x in mine if x.book != c.book] or mine).ids))
            for form in book_questions.FORMS:
                size = chars or int(0.7 * len(text))
                for _ in range(6):
                    made = book_questions.ask(text, lang, random.Random(f"question-tests:{c.key}:{form}"),
                                              other, size, forms=(form,), n=1)
                    if made is None:
                        break
                    excerpt, [(_, q, a)] = made
                    prompt = f"{excerpt}\n> {q}\n<"
                    ids = tok.encode(f"{prompt} {a}", add_special_tokens=False).ids
                    prefix = tok.encode(prompt, add_special_tokens=False).ids
                    if len(ids) + 2 <= context and ids[:len(prefix)] == prefix:
                        recs.append(data.Record(lang, "asked", len(recs), f"{prompt} {a}", ids, [], form,
                                                [(len(prefix), len(ids) + 1, 0)]))
                        break
                    size = int(0.75 * size)
    return recs


def question_records(chunks: list[data.Chunk], tok, count: int, chars: int, seed: str) -> list[data.Record]:
    """`count` records of the chat phase's book questions: an excerpt of
    about `chars` from a sentence drawn in a training passage, and up to
    three of its questions, in the corpus format. A record's passage, the
    other passage of its word question and the questions are drawn by
    `seed` and the record's number."""
    from training import book_questions
    by_lang: dict[str, list[data.Chunk]] = {}
    for c in chunks:
        if c.lang in book_questions.wordings():
            by_lang.setdefault(c.lang, []).append(c)
    pool = [c for lang in sorted(by_lang) for c in by_lang[lang]]
    texts: dict[str, str] = {}

    def text_of(c: data.Chunk) -> str:
        if c.key not in texts:
            texts[c.key] = tok.decode(list(c.ids))
        return texts[c.key]

    recs, made = [], 0
    while pool and len(recs) < count and made < 3 * count:
        rng = random.Random(f"chat-questions:{seed}:{made}")
        made += 1
        c = rng.choice(pool)
        asked = book_questions.ask(text_of(c), c.lang, rng, text_of(rng.choice(by_lang[c.lang])), chars,
                                   anywhere=True)
        if asked is None:
            continue
        text = book_questions.record(*asked)
        enc = tok.encode(text, add_special_tokens=False)
        recs.append(data.answered(data.Record(c.lang, "questions", len(recs), text, enc.ids,
                                              [s for s, _ in enc.offsets], "book_questions")))
    return recs


def sections(text: str, row: dict):
    """Split selections at inclusive, one-based paragraph ends before chunking."""
    if "section_ends" not in row:
        yield text
        return
    paragraphs = text.removesuffix("\n").split("\n\n")
    start = 0
    for end in row["section_ends"]:
        if type(end) is not int or not start < end <= len(paragraphs):
            raise ValueError(f"{row['document_id']}: invalid section end {end}")
        yield "\n\n".join(paragraphs[start:end]) + "\n"
        start = end
    if start != len(paragraphs):
        raise ValueError(f"{row['document_id']}: incomplete section coverage")


def document(row, raw, tok, known, context, minimum, cache: Path, parts: bool = False):
    """Keep compact ids and counts, never pickled objects. A shared document
    still takes its book and language from the current manifest. Each
    passage knows its section (`Chunk.part`); with `parts`, a cache from
    before sections were kept is rebuilt."""
    lang, doc, book = row["language"], row["document_id"], str(row["book_id"])
    if "section_ends" in row:
        # Identical text with different excerpt boundaries has different token spans.
        key = json.dumps([cache.stem, row["section_ends"]]).encode()
        cache = cache.with_stem(hashlib.sha256(key).hexdigest())
    if cache.exists():
        with np.load(cache) as z:
            ids = z["ids"]
            stats, spans = json.loads(str(z["index"]))
            part_of = z["parts"].tolist() if "parts" in z.files else None
        if part_of is not None or not parts:
            part_of = part_of or [0] * len(spans)
            return stats, [data.Chunk(lang, book, f"{doc}:{i}", array("I", ids[a:b].tobytes()), unseen, digest,
                                      part=p) for (i, a, b, unseen, digest), p in zip(spans, part_of, strict=True)]
    text = raw.decode("utf-8-sig")
    if any(s in text for s in common.SPECIALS):
        raise ValueError(f"{doc}: a template token in book text")
    stats = dict(tokens=0, words=0, chunks=0)
    packed, spans, found, part_of = array("I"), [], [], []
    passages = ((p, chunk) for p, part in enumerate(sections(text, row)) for chunk in chunks(tok, part, context - 2))
    for i, (p, (span, ids)) in enumerate(passages):
        forms = words(span)
        stats["chunks"] += 1
        stats["tokens"] += len(ids)
        stats["words"] += len(forms)
        if len(ids) < minimum or not forms:
            continue
        unseen = sum(w not in known for w in forms) / len(forms)
        digest = hashlib.sha256(" ".join(span.split()).encode("utf-8")).hexdigest()
        found.append(data.Chunk(lang, book, f"{doc}:{i}", array("I", ids), unseen, digest, part=p))
        spans.append((i, len(packed), len(packed) + len(ids), unseen, digest))
        part_of.append(p)
        packed.extend(ids)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{os.getpid()}.npz")
    np.savez(tmp, ids=np.asarray(packed), index=json.dumps((stats, spans)), parts=np.asarray(part_of, dtype=np.int32))
    tmp.replace(cache)
    return stats, found


def joined(chunks: list[data.Chunk], capacity: int, most: int) -> list[data.Chunk]:
    """Consecutive passages of one section of a document read as one, of at most
    `capacity` tokens (`[books] context`). The passages stay the ones cut at the
    model's context, deduplicated against held-out text there, so held-out text and
    its questions do not change: only the rows training reads them in grow. A
    passage left out (too short, or shared with held-out text) ends a run, and a
    run joins at most `most` passages: a passage asked in questions takes a row
    of the context for each (`BookSchedule.ask`)."""
    out, run, size = [], [], 0

    def close() -> None:
        if not run:
            return
        first, ids = run[0], array("I")
        for c in run:
            ids.extend(c.ids)
        if len(run) == 1:
            out.append(first)
            return
        unseen = sum(c.unseen * len(c.ids) for c in run) / len(ids)
        digest = hashlib.sha256("".join(c.digest for c in run).encode()).hexdigest()
        out.append(data.Chunk(first.lang, first.book, f"{first.key}+{len(run) - 1}", ids, unseen, digest,
                              first.sampling_group, first.part, tuple(len(c.ids) for c in run)))

    for c in chunks:
        doc, _, i = c.key.rpartition(":")
        if run:
            last_doc, _, last = run[-1].key.rpartition(":")
            if (doc != last_doc or int(i) != int(last) + 1 or c.part != run[-1].part
                    or size + len(c.ids) > capacity or len(run) == most):
                close()
                run, size = [], 0
        run.append(c)
        size += len(c.ids)
    close()
    return out


def book_context(cfg: dict, context: int) -> int:
    """The row of a book passage: `[books] context`, a whole multiple of the model's."""
    long = cfg.get("context", context)
    if type(long) is not int or long < context or long % context:
        raise ValueError(f"books.context {long!r} must be a whole multiple of the model's context {context}")
    return long


def load(cfg: dict, tok, context: int, nsm: dict[str, set[str]]) -> Books:
    """Keep entire works across languages and editions on one side of the split.
    With `[books] context` above `context`, training reads consecutive passages
    together in rows of that length (`joined`); held-out passages stay as they are."""
    long = book_context(cfg, context)
    root = Path(os.environ.get("NSM_BOOKS_ROOT", common.REPO / "civilization_books")).resolve()
    manifests = [inside(root, name) for name in common.training_manifests(root, cfg)]
    test = inside(root, cfg.get("held_manifest", "quality/held.jsonl"))
    minimum = int(cfg.get("min_tokens", 64))
    if "holdout" in cfg or not 1 <= minimum <= context - 2:
        raise ValueError("use a separate held_manifest and min_tokens that fits the context")
    digest = hashlib.sha256()
    for path in manifests:
        digest.update(path.read_bytes())
    meta = {"manifest_sha256": digest.hexdigest(), "held_manifest_sha256": common.sha256(test),
            "languages": {}, "min_tokens": minimum}
    if len(manifests) > 1:
        meta["manifests"] = {p.relative_to(root).as_posix(): common.sha256(p) for p in manifests}
    base = hashlib.sha256(f"v1:{context}:{minimum}:{tok.to_str()}".encode())
    keys = {}
    for lang, known in nsm.items():
        h = base.copy()
        h.update("\n".join(sorted(known)).encode())
        keys[lang] = h.hexdigest()
    rows = [row for path in manifests for row in common.read_jsonl(path)]
    held_rows = common.read_jsonl(test)
    held_books = {str(r["book_id"]) for r in held_rows}
    if held_books.intersection(str(r["book_id"]) for r in rows):
        raise ValueError("book_id appears in both train and held-out manifests")
    documents, train, held = set(), [], []
    for row in sorted(rows + held_rows, key=lambda r: r["document_id"]):
        lang, doc = row["language"], row["document_id"]
        if lang not in nsm:
            continue
        is_held = str(row["book_id"]) in held_books
        expected = "evaluation_only" if is_held else "eligible"
        selected = not is_held
        if row.get("selected_for_training") is not selected or row.get("training_eligibility") != expected:
            raise ValueError(f"{doc}: unexpected status for selected manifest")
        if doc in documents:
            raise ValueError(f"duplicate document_id {doc}")
        documents.add(doc)
        raw = inside(root, row["clean_path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["clean_sha256"]:
            raise ValueError(f"{doc}: clean_sha256 mismatch")
        cache = common.CHECKPOINTS / "_books" / keys[lang] / (row["clean_sha256"] + ".npz")
        counts, doc_chunks = document(row, raw, tok, nsm[lang], context, minimum, cache, parts=long > context)
        stats = meta["languages"].setdefault(lang, dict(documents=0, tokens=0, words=0, chunks=0, usable=0, held=0))
        stats["documents"] += 1
        for key, n in counts.items():
            stats[key] += n
        stats["usable"] += len(doc_chunks)
        for chunk in doc_chunks:
            chunk.sampling_group = row.get("sampling_group") or chunk.book
        if not doc_chunks:
            raise ValueError(f"{doc}: no usable chunks")
        if is_held:
            held.extend(doc_chunks)
            stats["held"] += len(doc_chunks)
        else:
            train.extend(doc_chunks)

    # Deduplicate matching passages within training and keep any shared
    # passage exclusively in evaluation, even across unrelated book IDs.
    seen = {c.digest for c in held}
    unique = []
    for c in train:
        if c.digest in seen:
            continue
        seen.add(c.digest)
        unique.append(c)
    meta["removed_duplicates"] = len(train) - len(unique)
    train = unique
    if long > context:
        meta["context"] = long
        meta["passages_joined"] = len(train)
        train = joined(train, long - 2, long // context)
        meta["passages"] = len(train)
    if any({c.lang for c in part} != set(nsm) for part in (train, held)):
        raise ValueError("need held-out text and training chunks in every configured language")
    for lang, stats in meta["languages"].items():
        stats["train_targets"] = sum(c.size for c in train if c.lang == lang)
        stats["held_targets"] = sum(c.size for c in held if c.lang == lang)
        stats["train_documents"] = sum(r["language"] == lang for r in rows)
    meta["books"] = len({c.book for c in train})
    meta["held_books"] = len({c.book for c in held})
    meta["held_sha256"] = hashlib.sha256("".join(c.digest for c in held).encode()).hexdigest()
    questions = []
    if cfg.get("questions") or cfg.get("reading_index"):
        path = common.HERE / cfg["questions"] if cfg.get("questions") else inside(root, cfg["reading_index"])
        meta["questions_sha256"] = common.sha256(path)
        rows = common.read_jsonl(path)
        # Keep the built-in extractive pilot auditable. Independent user
        # questions may also ask for answers in the reader's own words.
        if not cfg.get("questions") and any(not isinstance(r.get("answer"), str)
                                            or r["answer"] not in r.get("passage", "") for r in rows):
            raise ValueError("pilot answers must occur in their passages")
        questions = reading(rows, held, tok, context)
    asked = question_tests(held, tok, context, int(cfg.get("question_tests", 10)))
    meta["question_tests"] = len(asked)
    # the same at the chat phase's excerpt length, in every book run, so a control has them too
    short = question_tests(held, tok, context, int(cfg.get("question_tests", 10)),
                           int(cfg.get("question_chars", 300)))
    meta["question_tests_short"] = len(short)
    return Books(train, held, questions, meta, asked, short)


def reading(rows: list[dict], held: list[data.Chunk], tok, context: int) -> list[data.Record]:
    """One exact response per passage and question. Its close counts too."""
    by_key = {c.key: c for c in held}
    seen, recs = set(), []
    for i, row in enumerate(rows):
        if not all(isinstance(row.get(k), str) for k in ("chunk", "passage", "question", "answer")):
            raise ValueError(f"question {i + 1}: expected four text fields")
        c = by_key.get(row["chunk"])
        passage, q, answer = (row[k].strip() for k in ("passage", "question", "answer"))
        if c is None or not passage or passage not in tok.decode(list(c.ids)):
            raise ValueError(f"question {i + 1}: passage must come from the named held-out chunk")
        if any(s in passage + q + answer for s in common.SPECIALS):
            raise ValueError(f"question {i + 1}: unexpected template token")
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
    if {r.lang for r in recs} != {c.lang for c in held}:
        raise ValueError("provide at least one question per held-out language")
    return recs


def audit_draws(cfg: dict, corpus: Books, path: Path, targets: int, seed: int = 0):
    """Simulate a bounded sampler without building a model or training."""
    if targets <= 0:
        raise ValueError("the reference target count must be positive")
    opts = cfg["books"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerow(["lang", "request", "targets", "chunks", "groups", "books", "unique",
                         "max_repeat", "highest_share"])
        for request in (0.05, 0.1, 0.3):
            draws = data.sampled_books(corpus.train, opts, round(targets * request), seed)
            if minimum := common.book_min_passes(opts):
                # This audit covers the prose sampler before any question substitutions.
                draws.extend(data.missing_prose(corpus.train, draws, Counter(), minimum, seed))
            for lang in cfg["data"]["languages"]:
                selected = [c for c in draws if c.lang == lang]
                amounts = Counter()
                for c in selected:
                    amounts[c.sampling_group or c.book] += c.size
                total = sum(amounts.values())
                if not total:
                    raise ValueError("reference budget too small for every language")
                counts = Counter(c.key for c in selected)
                writer.writerow([lang, request, total, len(selected), len(amounts), len({c.book for c in selected}),
                                 len(counts), max(counts.values()), max(amounts.values()) / total])


def measure(cfg: dict, passages: Path | None = None, draws: Path | None = None,
            targets: int = 480_000_000) -> dict:
    cfg = dict(cfg, books=common.book_config(cfg))
    d, context = cfg["data"], cfg["model"]["context"]
    dataset = common.dataset(d["languages"], ["train"])
    name = tokenizer.for_config(cfg, dataset["version"])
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
    if corpus.questions:
        corpus.meta["reading_questions"] = len(corpus.questions)
    for lang, stats in corpus.meta["languages"].items():
        cost = stats["tokens"] / stats["words"]
        stats.update(costs[lang], book_tokens_per_word=cost, ratio=cost / costs[lang]["nsm_tokens_per_word"],
                     usable_share=stats["usable"] / stats["chunks"])
    if draws:
        audit_draws(cfg, corpus, draws, targets)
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
    parser.add_argument("--draws", type=Path)
    parser.add_argument("--targets", type=int, default=480_000_000)
    a = parser.parse_args()
    measured = measure(tomllib.loads(common.config_path(a.config).read_text(encoding="utf-8")), a.passages, a.draws,
                       a.targets)
    if a.out:
        common.write_json(a.out, measured)
    print(json.dumps(measured, indent=2))


if __name__ == "__main__":
    main()
