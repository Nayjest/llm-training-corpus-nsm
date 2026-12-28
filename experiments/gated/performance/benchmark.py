"""Paired Value + Gated training-step timings on local packed train records."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import statistics
import time
import tomllib
from contextlib import contextmanager
from copy import deepcopy

import torch
import transformers

from training import common, data, tokenizer
from training.model import build
from training.train import optimizer_of

from .prototype import backward_batch, decoder_for, fuse_

VARIANTS = ("fused", "chunked", "compile", "fused+compile", "fused+chunked",
            "chunked+compile", "fused+chunked+compile")


def recipe(size):
    name = "qwen3-xs-c" if size == "xs" else f"qwen3-{size}-c-e10"
    return tomllib.loads((common.HERE / "configs" / f"{name}.toml").read_text(encoding="utf-8"))


def packed_batches(cfg, seed, rows, context, samples):
    """Sample before encoding. Do not write to the trainer's token cache."""
    langs = cfg["data"]["languages"]
    release = common.dataset(langs, splits=["train"])
    name = tokenizer.for_config(cfg, release["version"])
    metadata = common.read_json(common.TOKENIZERS / name / "meta.json")
    if release != metadata["dataset"]:
        raise ValueError(f"Expected local training data for {name}")
    tok = tokenizer.load(name)
    if tok.get_vocab_size() != cfg["data"]["vocab"]:
        raise ValueError("Vocabulary mismatch")
    eos = data.eos_id(tok)
    records = []
    for lang in langs:
        texts = common.records(lang, "train")
        indices = random.Random(f"{seed}:{lang}").sample(range(len(texts)), samples)
        encoded = tok.encode_batch([texts[i] for i in indices], add_special_tokens=False)
        for i, enc in zip(indices, encoded, strict=True):
            records.append(data.Record(lang, "train", i, texts[i], enc.ids, []))
    seqs, _ = data.packed(records, context, eos, seed, 0, tok, cfg["data"]["layouts"])
    if len(seqs) < rows:
        raise ValueError(f"Need {rows} rows, packed {len(seqs)}. Increase --samples-per-language.")
    return seqs[:rows].long(), eos


def fingerprint(tensors):
    digest = hashlib.sha256()
    for t in tensors:
        digest.update(t.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def compile_times(enabled):
    """Measure Dynamo's compilation regions including lazy backward in pinned torch."""
    times = []
    if not enabled:
        yield times
        return
    from torch._dynamo.callback import callback_handler

    def begin(args):
        times.append(time.perf_counter())

    def end(args):
        times[-1] = time.perf_counter() - times[-1]

    callback_handler.register_start_callback(begin)
    callback_handler.register_end_callback(end)
    try:
        yield times
    finally:
        callback_handler.remove_start_callback(begin)
        callback_handler.remove_end_callback(end)


def measure(base, batches, eos, train, variant, args):
    device = batches.device
    cuda = device.type == "cuda"
    parts = variant.split("+")
    backend = args.backend if "compile" in parts else None
    chunk = args.chunk_size if "chunked" in parts else 0
    torch.compiler.reset()
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    model = deepcopy(base)
    if "fused" in parts:
        fuse_(model)
    model.to(device).train()
    if model.model.embed_tokens.weight is not model.lm_head.weight:
        raise RuntimeError("Device transfer broke tied embeddings")
    opt = optimizer_of(model, train)
    torch.manual_seed(args.seed)

    def now():
        if cuda:
            torch.cuda.synchronize(device)
        return time.perf_counter()

    def step(batch):
        loss = backward_batch(model, decoder, batch, eos, chunk)
        torch.nn.utils.clip_grad_norm_(model.parameters(), train["clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss

    with compile_times(backend) as times:
        start = now()
        decoder = decoder_for(model, backend)
        first = step(batches[0])
        cold = now() - start
        start = now()
        for batch in batches[1:1 + args.warmup]:
            step(batch)
        warmup = now() - start
        if backend and not times:
            raise RuntimeError("No compilation observed. Check torch.compile settings.")
        events = len(times)
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        start = now()
        losses = [step(batch) for batch in batches[1 + args.warmup:]]
        elapsed = now() - start
        peak = torch.cuda.max_memory_allocated(device) if cuda else None
        reserved = torch.cuda.max_memory_reserved(device) if cuda else None
        if len(times) != events:
            raise RuntimeError("Compilation in timed window. Increase warmup or fix graph specialization.")
    values = torch.stack([first, *losses]).cpu()
    if not torch.isfinite(values).all():
        raise FloatingPointError(f"Nonfinite loss for {variant}")
    return dict(variant=variant, backend=backend, chunk_size=chunk, compile_s=sum(times),
                cold_step_s=cold, warmup_s=warmup, elapsed_s=elapsed,
                ms_per_step=elapsed * 1000 / args.steps, peak_allocated_bytes=peak,
                peak_reserved_bytes=reserved, first_loss=values[0].item(), last_loss=values[-1].item())


def benchmark(size, args):
    cfg = recipe(size)
    context = args.context or cfg["model"]["context"]
    batch = args.batch or cfg["train"]["batch"]
    if not 2 <= context <= cfg["model"]["context"]:
        raise ValueError("Context must be between 2 and the configured maximum")
    rows = (1 + args.warmup + args.steps) * batch
    seqs, eos = packed_batches(cfg, args.seed, rows, context, args.samples_per_language)
    valid = int((seqs[-args.steps * batch:, 1:] >= 0).sum())
    batches = seqs.view(-1, batch, context).to(args.device)
    base = build(cfg, cfg["data"]["vocab"], eos, args.seed)
    cuda = args.device == "cuda"
    version = common.stats()["version"]
    meta = dict(size=size, config=cfg["name"], device=args.device, seed=args.seed,
                gpu=torch.cuda.get_device_name() if cuda else None, torch=torch.__version__,
                cuda=torch.version.cuda, transformers=transformers.__version__,
                precision="bf16-autocast" if cuda else "fp32", threads=torch.get_num_threads(),
                dataset=version, tokenizer=tokenizer.for_config(cfg, version),
                samples_per_language=args.samples_per_language,
                context=context, batch=batch, steps=args.steps, warmup=args.warmup,
                valid_targets=valid, batches_sha256=fingerprint([seqs]),
                initial_weights_sha256=fingerprint(base.parameters()))
    variants = ["control", *args.variants]
    paired = {v: [] for v in variants}
    for repeat in range(args.repeats):
        results = {}
        for variant in (variants if repeat % 2 == 0 else reversed(variants)):
            row = measure(base, batches, eos, cfg["train"], variant, args)
            row["tokens_per_s"] = valid / row["elapsed_s"]
            results[variant] = row
            print(json.dumps(dict(**meta, repeat=repeat + 1, **row)), flush=True)
        for variant, row in results.items():
            tolerance = 1e-2 if cuda else 2e-5
            if abs(row["first_loss"] - results["control"]["first_loss"]) > tolerance:
                raise RuntimeError(f"{variant} first loss differs from control by more than {tolerance}")
            paired[variant].append(row["tokens_per_s"] / results["control"]["tokens_per_s"])
    for variant, ratios in paired.items():
        print(json.dumps(dict(size=size, variant=variant, paired_speedups=ratios,
                              median_speedup=statistics.median(ratios))), flush=True)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--sizes", nargs="+", choices=("xs", "s", "m", "l"), type=str.lower)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=["fused", "chunked", "compile"])
    parser.add_argument("--backend", choices=("inductor", "eager"))
    parser.add_argument("--seed", type=int, default=7)
    for name in ("batch", "context", "steps", "warmup", "repeats", "chunk-size", "samples-per-language"):
        parser.add_argument("--" + name, type=positive)
    args = parser.parse_args()
    cuda = args.device == "cuda"
    if cuda and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        parser.error("CUDA timing requires an available BF16 GPU")
    if len(set(args.variants)) != len(args.variants):
        parser.error("Specify each variant once")
    args.backend = args.backend or ("inductor" if cuda else "eager")
    args.steps = args.steps or (30 if cuda else 5)
    args.warmup = args.warmup or (5 if cuda else 2)
    args.repeats = args.repeats or (3 if cuda else 2)
    args.chunk_size = args.chunk_size or (1024 if cuda else 64)
    args.samples_per_language = args.samples_per_language or (2048 if cuda else 128)
    if not cuda:
        args.batch = args.batch or 2
        args.context = args.context or 128
    for size in args.sizes or (["s", "m", "l"] if cuda else ["xs"]):
        benchmark(size, args)


if __name__ == "__main__":
    main()
