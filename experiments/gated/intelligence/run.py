"""Paired counterfactual probe of one local NSM chat export. No checkpoint writes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from training import bench
from training.common import DATASETS, END, EOS, sha256
from training.data import chat_prompt
from training.model import autocast, load_model

from .evaluation import paired, panels, polar, summarize_groups, tally
from .groups import generate
from .objective import collate, encode, group_results, objective, schedule, scores


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def weights_digest(path):
    hashes = {}
    for file in sorted(path.glob("*.safetensors")):
        h = hashlib.sha256()
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        hashes[file.name] = h.hexdigest()
    return hashes


def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train(model, plan, pad, device, args, weight):
    torch.manual_seed(args.seed)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    history = []
    input_tokens = padded = gold_tokens = 0
    sync(device)
    start = time.perf_counter()
    for batch in plan:
        tensors = collate(batch, pad, model.config.max_position_embeddings, device)
        padded += tensors[0].numel()
        input_tokens += sum(len(p) + len(a) - 1 for r in batch for p in r.prompts for a in r.answers)
        gold_tokens += sum(len(a) for r in batch for a in r.answers)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device):
            logp, _ = scores(model, tensors)
            loss, ce, contrast = objective(logp, weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append(torch.stack([ce.detach(), contrast.detach()]))
    sync(device)
    elapsed = time.perf_counter() - start
    curve = torch.stack(history).cpu()
    budget = {"steps": len(plan), "groups": sum(map(len, plan)), "gold_tokens": gold_tokens,
              "candidate_input_tokens": input_tokens, "padded_input_tokens": padded}
    return {"budget": budget, "weight": weight, "seconds": elapsed, "input_tokens_s": input_tokens / elapsed,
            "ce_first_last": curve[[0, -1], 0].tolist(), "contrast_first_last": curve[[0, -1], 1].tolist()}


@torch.inference_mode()
def bench_rows(model, tok, items, device, args):
    """Match the repository's greedy chat format, with an explicit quick-run token cap."""
    eos, end = tok.token_to_id(EOS), tok.token_to_id(END)
    answers, ended = [], []
    for batch in batches(items, args.eval_batch):
        prompts = [chat_prompt(bench.chat_messages(i)) for i in batch]
        seq = [[eos] + tok.encode(p, add_special_tokens=False).ids for p in prompts]
        width = max(map(len, seq))
        if width + args.max_new > model.config.max_position_embeddings:
            raise ValueError("bench prompt plus --max-new exceeds the export context")
        ids = torch.tensor([[eos] * (width - len(s)) + s for s in seq], device=device)
        mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seq], device=device)
        with autocast(device):
            output = model.generate(input_ids=ids, attention_mask=mask, do_sample=False,
                                    max_new_tokens=args.max_new, eos_token_id=[eos, end], pad_token_id=eos)
        for row in output[:, width:].tolist():
            stop = next((i for i, t in enumerate(row) if t in (eos, end)), len(row))
            answers.append(tok.decode(row[:stop], skip_special_tokens=True).split("\n")[0])
            ended.append(stop < len(row) and row[stop] == end)
    return bench.score(items, answers, ended)


@torch.inference_mode()
def evaluate(model, tok, test, subsets, device, args):
    model.eval()
    rows = []
    for batch in batches(test, args.eval_batch):
        inputs = collate(batch, tok.token_to_id(EOS), model.config.max_position_embeddings, device)
        with autocast(device):
            logp, exact = scores(model, inputs)
        if not torch.isfinite(logp).all():
            raise ValueError("nonfinite evaluation score")
        rows.extend(group_results(batch, logp, exact))
    result = {"synthetic": summarize_groups(rows)}
    flags = {"whole": [r["whole"] for r in rows], "forced_whole": [r["forced_whole"] for r in rows]}
    details = {"synthetic": rows}
    for panel, items in subsets.items():
        details[panel] = bench_rows(model, tok, items, device, args)
        flags[panel] = [r["passed"] for r in details[panel]]
        result[panel] = tally(flags[panel])
        result[panel]["ended"] = sum(r["ended"] for r in details[panel])
        if panel == "polar":
            for label in ("yes", "no"):
                part = [r["passed"] for item, r in zip(items, details[panel], strict=True) if polar(item) == label]
                result[panel][label] = tally(part)
                if part:
                    flags[f"polar_{label}"] = part
    return result, flags, details


def run(args):
    device = torch.device(args.device)
    path = args.export.resolve(strict=True)
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    train_groups = generate("train", args.train_keys)
    test_groups = generate("test", args.test_keys)
    train_data, test = encode(tok, train_groups), encode(tok, test_groups)
    plan = schedule(train_data, args.steps, args.seed)
    subsets = panels(args.panel_limit)
    report = {
        "export": str(path), "tokenizer_sha256": sha256(path / "tokenizer.json"),
        "config_sha256": sha256(path / "config.json"), "torch": torch.__version__,
        "weights_sha256": weights_digest(path),
        "workspace_dataset": json.loads((DATASETS / "stats.json").read_text("utf-8"))["version"],
        "settings": {k: v for k, v in vars(args).items() if k not in ("export", "out")},
        "plan_sha256": digest([[(r.group.key, r.group.lang) for r in batch] for batch in plan]),
        "groups_sha256": digest([list(g.rows()) for g in train_groups + test_groups]),
        "bench_sha256": digest(subsets), "arms": {}, "comparisons": {},
    }
    flags, details = {}, {}
    # Reload to isolate parameters, optimizer state and gradients. Evaluate baseline before the first update.
    for arm, weight in (("control", 0.0), ("contrast", args.weight)):
        torch.manual_seed(args.seed)
        model = load_model(path, local_files_only=True, dtype=torch.float32).to(device)
        report["model_type"] = model.config.model_type
        if arm == "control":
            report["arms"]["baseline"], flags["baseline"], details["baseline"] = evaluate(
                model, tok, test, subsets, device, args)
        training = train(model, plan, tok.token_to_id(EOS), device, args, weight)
        result, flags[arm], details[arm] = evaluate(model, tok, test, subsets, device, args)
        report["arms"][arm] = {**result, "training": training}
        del model
    if report["arms"]["control"]["training"]["budget"] != report["arms"]["contrast"]["training"]["budget"]:
        raise RuntimeError("unmatched training budgets")
    for before, after in (("baseline", "control"), ("baseline", "contrast"), ("control", "contrast")):
        report["comparisons"][f"{after}_vs_{before}"] = {
            k: paired(flags[before][k], flags[after][k]) for k in flags[before]}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as file:
            json.dump({**report, "rows": details}, file, ensure_ascii=False, indent=2, allow_nan=False)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="new JSON file including paired per-item results")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=0, help="schedule and training seed, data are fixed")
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--train-keys", type=int, default=96)
    parser.add_argument("--test-keys", type=int, default=48)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight", type=float, default=0.1)
    parser.add_argument("--eval-batch", type=int, default=4, help="synthetic groups or bench questions")
    parser.add_argument("--panel-limit", type=int, default=12, help="per language and panel, 0 for full bench")
    parser.add_argument("--max-new", type=int, default=32)
    parser.add_argument("--smoke", action="store_true", help="tiny CPU wiring check, overrides run lengths")
    args = parser.parse_args(argv)
    if args.smoke:
        args.device = "cpu"
        args.steps, args.train_keys, args.test_keys, args.panel_limit, args.max_new = 2, 6, 3, 1, 4
    if args.out and args.out.exists():
        parser.error("--out must be a new file")
    if min(args.steps, args.train_keys, args.test_keys, args.eval_batch, args.max_new) < 1 or args.panel_limit < 0:
        parser.error("counts must be positive, except --panel-limit 0")
    if not all(math.isfinite(x) and x > 0 for x in (args.lr, args.weight)):
        parser.error("--lr and --weight must be finite and positive")
    args.panel_limit = args.panel_limit or None
    return args


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2, allow_nan=False))
