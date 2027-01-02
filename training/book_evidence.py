"""Trace each conceptual source to a run's verified book plan, separately from scoring."""

import hashlib
import json
from collections import Counter, defaultdict
from functools import lru_cache

from training import books, common, data


@lru_cache(maxsize=1)
def pool(settings, context, languages, tokenizer):
    from tokenizers import Tokenizer
    # Known words affect difficulty sorting, not pool membership or book_draws.
    return books.load(json.loads(settings), Tokenizer.from_str(tokenizer), context, {lang: set() for lang in languages})


def draw_counts(info, corpus, schedule=None):
    """Check the original budget and the complete multiset before attributing a draw."""
    cfg = info["config"]["books"]
    recorded = info["dataset"]["books"]
    for field in ("manifest_sha256", "held_manifest_sha256", "held_sha256", "questions_sha256"):
        if recorded.get(field) != corpus.meta.get(field):
            raise ValueError(f"{field} differs from training")
    if recorded["schedule"] != cfg.get("schedule", "ordered"):
        raise ValueError("different book schedule")
    fixed = cfg.get("fixed_rows", False)
    total = recorded["nsm_targets"] + recorded.get("replaced_targets", 0)
    share = float(cfg.get("share", 0.3))
    budget = 0 if recorded["schedule"] in ("none", "levels") else int(total * share / (1 if fixed else 1 - share))
    drawn = data.sampled_books(corpus.train, cfg, budget, info["seed"])
    if minimum := common.book_min_passes(cfg):
        epochs = schedule.chunks if schedule is not None else ()
        questions = Counter(c.key[:-1] for epoch in epochs for c in epoch if c.key.endswith("?"))
        extra = data.missing_prose(corpus.train, drawn, questions, minimum, info["seed"])
        if len(extra) != recorded["extra_prose_rows"]:
            raise ValueError("additional prose count differs from training")
        drawn.extend(extra)
    counts = Counter(c.key for c in drawn)
    if schedule is not None:
        # Question rows retain their source key with a '?' suffix but can be shorter.
        placed = [c for epoch in schedule.chunks for c in data.passages(epoch)]
        if Counter(c.key.removesuffix("?") for c in placed) != counts:
            raise ValueError("placed chunks differ from draws")
    else:
        placed = drawn
    amounts = Counter()
    for c in placed:
        amounts[c.lang] += c.size
    if (len(drawn), len(counts), dict(amounts)) != (recorded["draws"], recorded["unique"], recorded["book_targets"]):
        raise ValueError("draw count, unique chunks or per-language tokens differ from training")
    return counts


def chat_excerpts(info, corpus, tok, questions):
    """Recover the excerpt in each question record packed into the chat rows actually used."""
    cfg = info["config"]
    recorded = info["dataset"]["books"].get("chat_questions")
    if not recorded:
        return []
    context, seed = cfg["model"]["context"], info["seed"]
    if questions is None:
        from training.train import chat_questions

        target = max(1, round(float(cfg["chat"].get("share", 0.05)) * info["steps"]))
        rows = round(float(cfg["books"]["chat_questions"]) * target * cfg["train"]["batch"])
        questions = chat_questions(corpus, tok, data.eos_id(tok), context, rows,
                                   int(cfg["books"].get("question_chars", 300)), seed)
    n = recorded["rows"]
    args = (questions, context, seed + 7919, 0, tok, {"chat": 1.0})
    at = data.rows_of(*args)
    packed, _, masks = data.packed(questions, context, data.eos_id(tok), *args[2:], answer_only=True)
    # The trainer's recorded count includes a dropped record (row -1). Never credit it.
    if (len(packed) < n or int((at < n).sum()) != recorded["records"]
            or int(masks[:n].sum()) != recorded["answer_tokens"]):
        raise ValueError("chat question rows, records or answer tokens differ from training")
    return [" ".join(r.text.partition("\n> ")[0].split())
            for r, idx in zip(questions, at, strict=True) if 0 <= idx < n]


def replay(info, corpus, tok, sources, schedule=None, questions=None):
    counts = draw_counts(info, corpus, schedule)
    documents = defaultdict(list)
    for c in corpus.train:
        documents[c.key.rpartition(":")[0]].append(c)
    placed = defaultdict(list)
    if schedule is not None:
        for epoch in schedule.chunks:
            for c in data.passages(epoch):
                placed[c.key.removesuffix("?")].append(c)
    excerpts = chat_excerpts(info, corpus, tok, questions)
    topics = {}

    def matches(c, anchor):
        return anchor in " ".join(tok.decode(list(c.ids)).split())

    for topic, source in sources.items():
        doc, anchor = source["document_id"], source["anchor"]
        hits = [c for c in documents[doc] if matches(c, anchor)]
        if len(hits) != 1:
            # Missing languages, split anchors and ambiguous matches are not evidence of zero draws.
            topics[topic] = dict(status="unresolved", matches=len(hits))
            continue
        chunk, = hits
        if chunk.book != source["book_id"] or chunk.lang != source["language"]:
            raise ValueError(f"{topic}: source work or language mismatch")
        key = chunk.key
        main = counts[key] if schedule is None else sum(matches(c, anchor) for c in placed[key])
        topics[topic] = dict(status="verified_plan", chunk=key, draws=counts[key],
                             main_anchor_rows=main, chat_anchor_records=sum(anchor in x for x in excerpts))
    digest = hashlib.sha256(json.dumps(sorted(counts.items())).encode()).hexdigest()
    return dict(draws_sha256=digest, manifest_sha256=corpus.meta["manifest_sha256"], topics=topics)


def for_run(info, tok, sources, weights, corpus=None, schedule=None, questions=None, replay_run=False):
    """Never infer exposure from eligibility or the historical reference chunk."""
    def unknown(reason):
        return dict(topics={topic: dict(status=reason) for topic in sources})

    if weights != "final" or info.get("from"):
        return unknown("partial_or_inherited")
    cfg = info["config"]
    if "books" not in info["dataset"]:
        return unknown("books_disabled" if cfg.get("books", {}).get("enabled") is False else "no_record")
    if cfg["train"].get("steps") or cfg["train"].get("plateau"):
        return unknown("possibly_partial_schedule")
    if cfg["books"].get("chat_questions") and "chat_questions" not in info["dataset"]["books"]:
        return unknown("missing_chat_record")
    if corpus is None:
        if not replay_run or info["dataset"]["books"].get("question_rows"):
            return unknown("schedule_unavailable")
        opts = json.dumps(cfg["books"], sort_keys=True)
        corpus = pool(opts, cfg["model"]["context"], tuple(info["dataset"]["languages"]), tok.to_str())
    return replay(info, corpus, tok, sources, schedule, questions)
