"""Compare the final weights of one run with matched short continuations."""

import argparse
import copy
import hashlib
from pathlib import Path
import tempfile
import time

import torch
from tokenizers import Tokenizer

from experiments.refinement.analyze import original_items
from training import bench, bench_v1, check_instructions, common, data, train
from training.chat_phase import lr_schedule, replay_sample
from training.model import load_model, prepare
from training.packed import PackedForCausalLM, unpack


def sample(info, tok):
    """Match the historical continuation on unweighted runs, sampling before encoding."""
    rows = []
    for code in info["dataset"]["languages"]:
        text = common.dataset_file(code, "train.txt", info["dataset"]["version"])
        if hashlib.sha256(text.encode()).hexdigest() != info["dataset"]["sha256"][code + "/train.txt"]:
            raise ValueError(f"{code}: the training split changed")
        texts = [s for s in text.rstrip("\n").split("\n\n") if s]
        drawn = replay_sample(texts, info["seed"], code, 2400)
        rows.extend(data.encode(tok, code, "train", texts=drawn))
    return data.fitting(rows, info["config"]["model"]["context"])


def measure(model, tok, langs, dest):
    model.eval()
    items = original_items()
    prompts = [data.chat_prompt(bench.chat_messages(i)) for i in items]
    texts, ends = bench.generate_chat(model, tok, data.eos_id(tok), tok.token_to_id(common.END),
                                      prompts, batch=96)
    rows = bench_v1.score(items, texts, ends)
    bench.write(dest.with_suffix(".jsonl"), rows)
    checks = {}
    for options in (True, False):
        for task, cases in check_instructions.questions(langs, options=options).items():
            key = task if options else "bare_" + task
            checks[key] = check_instructions.check(model, tok, cases)
    return dict(bench=bench.totals(rows), ended=sum(ends), checks=checks)


def run(source, out, arms):
    start = time.monotonic()
    weights = source.parents[1] / "checkpoints" / source.name / "final"
    info = common.read_json(source / "run.json")
    cfg = info["config"]
    if (info["status"] != "done" or info["dataset"].get("chat_instructions") or
            cfg["data"].get("weights") or cfg.get("skills") or cfg.get("books") or
            cfg["model"].get("logit_scale", 1) != 1):
        raise ValueError("use a finished unweighted text run without refinement or skill rows")
    seed = info["seed"]
    langs = info["dataset"]["languages"]
    tok = Tokenizer.from_file(str(weights / "tokenizer.json"))
    base = load_model(weights, local_files_only=True)
    records = None
    out.mkdir(exist_ok=True, parents=True)
    digest = common.sha256(weights / "model.safetensors")
    for arm in arms:
        destination = out / f"{source.name}-{arm}.json"
        if destination.exists():
            previous = common.read_json(destination)
            if previous["weights"] != digest or previous["arm"] != arm:
                raise ValueError(f"{destination}: different source weights or arm")
            continue
        torch.manual_seed(seed)
        stats = {}
        if arm == "base":
            model = copy.deepcopy(base).cuda()
        else:
            if records is None:
                records = sample(info, tok)
            model = prepare(copy.deepcopy(base), dict(cfg["model"], backend="packed"), from_export=True).cuda()
            rate, lr, steps = ARMS[arm]
            opts = dict(cfg["train"], batch=8)
            opt = train.optimizer_of(model, opts)
            with tempfile.TemporaryDirectory() as temp:
                done, tokens = train.chat_phase(
                    model, opt, records, tok, data.eos_id(tok), cfg["model"]["context"],
                    seed + 7919, steps, opts, lr_schedule(lr, steps), Path(temp) / "metrics.jsonl",
                    0, 0, 0, instruction_rate=rate, languages=langs, instruction_stats=stats)
            if done != steps:
                raise ValueError("incomplete replay")
            stats.update(steps=done, supervised=tokens, lr=lr, rate=rate)
            del opt
            if isinstance(model, PackedForCausalLM):
                model = unpack(model)
        print(arm, "scoring at", round(time.monotonic() - start, 1), flush=True)
        result = measure(model, tok, langs, destination)
        result.update(source=source.name, seed=seed, arm=arm, stats=stats,
                      weights=digest)
        common.write_json(destination, result)
        print(arm, result["bench"]["all"], {k: (v["passed"],v["complete"]) for k,v in result["checks"].items()},
              "elapsed", round(time.monotonic() - start, 1), flush=True)
        del model
        torch.cuda.empty_cache()


# The two rates use identical replay draws. The lower peak tests update size.
ARMS = {"base": (0, 0, 0), "replay": (0, 6e-5, 96), "fresh": (.5, 6e-5, 96),
        "low": (.5, 1.5e-5, 96), "lowreplay": (0, 1.5e-5, 96)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("arms", choices=ARMS, nargs="+")
    args = parser.parse_args()
    run(args.source.resolve(), args.out, args.arms)
