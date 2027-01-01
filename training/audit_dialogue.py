"""Exercise the full configured chat data path on CPU, stopping before model.forward."""
import argparse
from array import array
import hashlib
import json
from pathlib import Path
from time import perf_counter
import tomllib

from training import common, contrast, data, dialogue, tokenizer
from training.train import chat_batches


def corpus(tok, languages, context, *, rotation=None):
    # Keep one language's type index at a time. Training appends the rotated
    # access slice in language order after all static records.
    recs, fresh = [], []
    for lang in languages:
        start = len(recs)
        for part in dialogue.chunks(enumerate(common.records(lang, "train"))):
            encs = tok.encode_batch([s for _, s in part], add_special_tokens=False)
            for (i, text), enc in zip(part, encs, strict=True):
                if len(enc.ids) + 2 <= context:
                    recs.append(data.Record(lang, "train", i, text, array("I", enc.ids), []))
        if rotation:
            fixed, last = rotation(lang, recs[start:])
            recs[start:] = fixed
            fresh.extend(last)
        if any(not r.type for r in recs[start:]):
            types = data.types(lang)
            for r in recs[start:]:
                r.type = types.get(r.text.strip("\n"), "")
            del types
        recs[start:] = data.training_sources(recs[start:], live_dialogue=True)
        print(lang, len(recs)+len(fresh), "cumulative replay candidates", flush=True)
    return recs + fresh


def measure(cfg, seed, folder, *, replay_control=False):
    d = cfg["data"]
    if (cfg.get("skills") or cfg.get("books", {}).get("enabled") or
            d.get("weights") or d.get("pool") or d.get("first")):
        raise ValueError("use the dialogue profile with ordinary release replay")
    languages = d["languages"]
    context = cfg["model"]["context"]
    recipe = dialogue.options(cfg["chat"], languages)
    families = contrast.options(cfg["chat"], languages)
    if replay_control and families is None:
        raise ValueError("--replay-control needs a chat.contrast profile")
    contrast_stats = {}
    version = common.dataset(languages)["version"]
    name = tokenizer.for_config(cfg, version)
    tok = tokenizer.load(name)
    eos = data.eos_id(tok)
    rotate = contrast.rotation(cfg, seed, tok, contrast_stats) if families else None
    recs = corpus(tok, languages, context, rotation=rotate)
    extra, result = {}, {}
    total = batches = rows = 0
    digest = hashlib.sha256()
    # Both arms have the same rotated candidates and ordinary instructions.
    # Time only the chat path, excluding tokenization of the shared corpus.
    start = perf_counter()
    with (folder / "train.jsonl").open("x", encoding="utf-8", newline="\n") as out:
        for ids, targets, fill in chat_batches(
                recs, tok, eos, context, seed+7919, recipe["steps"], cfg["train"]["batch"],
                languages=languages, instruction_stats=extra, instruction_rows=common.INSTRUCTION_ROWS,
                instruction_rate=common.instruction_rate(cfg), dialogue_config=recipe,
                dialogue_stats=result, save=out, contrast_config=None if replay_control else families,
                contrast_stats=contrast_stats):
            digest.update(ids.numpy().tobytes())
            digest.update(targets.numpy().tobytes())
            total += int(targets.ne(-100).sum())
            batches += 1
            rows += len(ids)
    seconds = perf_counter() - start
    if batches != recipe["steps"]:
        raise ValueError(f"short phase: {batches}")
    return dict(dataset=version, seed=seed, tokenizer=name, tokenizer_sha256=common.sha256(
                common.TOKENIZERS / name / "tokenizer.json"), config=cfg, replay_candidates=len(recs),
                batches=batches, rows=rows, fill=fill, targets=total, batch_sha256=digest.hexdigest(),
                instructions=extra, dialogue=result,
                **(dict(contrast=contrast_stats, replay_control=replay_control, chat_seconds=seconds)
                   if families else {}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("training/configs/experiments/dialogue/l-dialogue.toml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replay-control", action="store_true",
                        help="keep the contrast profile's rotation and steps but leave its rows in replay")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    result = measure(tomllib.loads(common.config_path(args.config).read_text("utf-8")), args.seed, args.out,
                     replay_control=args.replay_control)
    with (args.out / "audit.json").open("x", encoding="utf-8", newline="\n") as out:
        print(json.dumps(result, indent=2, ensure_ascii=False), file=out)
    print(result["batches"], "batches", result["targets"], "targets")
    print({k: v for k, v in result["dialogue"].items() if k != "cells"})
    if "contrast" in result:
        print("chat data path", round(result["chat_seconds"], 2), "seconds")
        print({k: v for k, v in result["contrast"].items() if k not in ("cells", "access_rotation")})


if __name__ == "__main__":
    main()
