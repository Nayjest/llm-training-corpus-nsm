"""Independently replay the seed 0 training inputs and targets on CPU."""
import gc
import hashlib
import json
import math
from pathlib import Path

from training import books, common, data, tokenizer, train
from .inputs import recipe, BPE, digest


def replay():
    cfg = recipe("s")
    for s in "sml":
        print(s, hashlib.sha256(json.dumps(recipe(s), sort_keys=True).encode()).hexdigest(), flush=True)
    ctx, d = cfg["model"]["context"], cfg["data"]
    name = tokenizer.for_config(cfg, "0.32.0")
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
    fingerprint = hashlib.sha256(json.dumps(corpus.meta, sort_keys=True).encode()).hexdigest()
    result = {"books": fingerprint, "seeds": {}}
    print("books", fingerprint, flush=True)
    for seed in (0,):
        schedule = data.BookSchedule(rows, corpus.train, cfg["books"], 1, ctx, seed, tok, d["layouts"])
        ids, _ = schedule.packed(rows, ctx, data.eos_id(tok), seed, 0, tok, d["layouts"])
        text = [math.ceil(len(ids)/cfg["train"]["batch"]), int((ids[:, 1:] >= 0).sum()), digest(ids)]
        print(seed, *text, flush=True)
        extra_rows = schedule.meta["extra_prose_rows"]
        if schedule.meta["full_passes"] < 1:
            raise ValueError("missing full pass")
        print("schedule",schedule.meta["full_passes"], schedule.meta["extra_prose_rows"], flush=True)
        batch = cfg["train"]["batch"]
        target = round(math.ceil(len(ids)/batch)*cfg["chat"]["share"])
        del ids, schedule
        x, y = hashlib.sha256(), hashlib.sha256()
        tokens, stats = 0, {}
        for ids, labels, _ in train.chat_batches(
                rows, tok, data.eos_id(tok), ctx, seed + 7919, target, batch,
                instruction_rate=cfg["chat"]["instruction_rate"], languages=d["languages"],
                instruction_stats=stats, instruction_rows=common.INSTRUCTION_ROWS):
            x.update(ids.contiguous().numpy())
            y.update(labels.contiguous().numpy())
            tokens += int((labels != -100).sum())
        print("chat", seed, target, tokens, x.hexdigest(), y.hexdigest(), flush=True)
        result["seeds"][str(seed)] = dict(text=text, extra_prose_rows=extra_rows,
                                        chat=[target, tokens, x.hexdigest(), y.hexdigest()])
        gc.collect()
    output = Path(__file__).with_name("replay.json")
    if output.exists() and json.loads(output.read_bytes()) != result:
        raise ValueError("saved inputs differ from the CPU replay")
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    replay()
