"""Rebuild all three packed text streams from release files on CPU, without training."""
import gc
import hashlib
import json
import math

from training import books, common, data, tokenizer
from .run import recipe, BPE, digest


def replay():
    cfg = recipe("s")
    cfg["train"]["epochs"] = 1
    ctx, d = cfg["model"]["context"], cfg["data"]
    name = tokenizer.for_config(cfg, "0.31.1")
    if common.sha256(common.TOKENIZERS/name/"tokenizer.json") != BPE:
        raise ValueError("tokenizer mismatch")
    tok = tokenizer.load(name)
    rows, vocab = [], {}
    for lang in d["languages"]:
        recs = data.encode(tok, lang, "train")
        vocab[lang] = {w for r in recs for w in books.words(r.text)}
        for r in recs:
            r.starts = []
        rows.extend(data.fitting(recs, ctx))
        del recs
    corpus = books.load(cfg["books"], tok, ctx, vocab)
    print("books", hashlib.sha256(json.dumps(corpus.meta, sort_keys=True).encode()).hexdigest(), flush=True)
    for seed in range(3):
        schedule = data.BookSchedule(rows, corpus.train, cfg["books"], 1, ctx, seed, tok, d["layouts"])
        ids, _ = schedule.packed(rows, ctx, data.eos_id(tok), seed, 0, tok, d["layouts"])
        print(seed, math.ceil(len(ids)/cfg["train"]["batch"]), int((ids[:, 1:] >= 0).sum()), digest(ids), flush=True)
        del ids, schedule
        gc.collect()


if __name__ == "__main__":
    replay()
