"""Exercise the full configured chat data path on CPU, stopping before model.forward."""
import argparse
from array import array
import hashlib
import json
from pathlib import Path
import tomllib

from training import common, data, dialogue, tokenizer
from training.train import chat_batches


def corpus(tok, languages, context):
    # Same fitting and order as training, compact storage, no writes to the training cache.
    recs = []
    for lang in languages:
        for part in dialogue.chunks(enumerate(common.records(lang, "train"))):
            encs = tok.encode_batch([s for _, s in part], add_special_tokens=False)
            for (i, text), enc in zip(part, encs, strict=True):
                if len(enc.ids) + 2 <= context:
                    recs.append(data.Record(lang, "train", i, text, array("I", enc.ids), []))
        print(lang, len(recs), "cumulative replay candidates", flush=True)
    return recs


def measure(cfg, seed, folder):
    d = cfg["data"]
    if (cfg.get("skills") or cfg.get("books", {}).get("enabled") or
            d.get("weights") or d.get("pool") or d.get("first")):
        raise ValueError("use the dialogue profile with ordinary release replay")
    languages = d["languages"]
    context = cfg["model"]["context"]
    recipe = dialogue.options(cfg["chat"], languages)
    version = common.dataset(languages)["version"]
    name = tokenizer.for_config(cfg, version)
    tok = tokenizer.load(name)
    eos = data.eos_id(tok)
    recs = corpus(tok, languages, context)
    extra, result = {}, {}
    total = batches = rows = 0
    digest = hashlib.sha256()
    with (folder / "train.jsonl").open("x", encoding="utf-8", newline="\n") as out:
        for ids, targets, fill in chat_batches(
                recs, tok, eos, context, seed+7919, recipe["steps"], cfg["train"]["batch"],
                languages=languages, instruction_stats=extra, instruction_rows=common.INSTRUCTION_ROWS,
                instruction_rate=common.instruction_rate(cfg), dialogue_config=recipe,
                dialogue_stats=result, save=out):
            digest.update(ids.numpy().tobytes())
            digest.update(targets.numpy().tobytes())
            total += int(targets.ne(-100).sum())
            batches += 1
            rows += len(ids)
    if batches != recipe["steps"]:
        raise ValueError(f"short phase: {batches}")
    return dict(dataset=version, seed=seed, tokenizer=name, tokenizer_sha256=common.sha256(
                common.TOKENIZERS / name / "tokenizer.json"), config=cfg, replay_candidates=len(recs),
                batches=batches, rows=rows, fill=fill, targets=total, batch_sha256=digest.hexdigest(),
                instructions=extra, dialogue=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("training/configs/qwen3-l-dialogue.toml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    result = measure(tomllib.loads(args.config.read_text("utf-8")), args.seed, args.out)
    with (args.out / "audit.json").open("x", encoding="utf-8", newline="\n") as out:
        print(json.dumps(result, indent=2, ensure_ascii=False), file=out)
    print(result["batches"], "batches", result["targets"], "targets")
    print({k: v for k, v in result["dialogue"].items() if k != "cells"})


if __name__ == "__main__":
    main()
