"""One matched 4XS CPU chat update per arm. This is a wiring check only."""

from __future__ import annotations

import json
import tempfile
import tomllib
from pathlib import Path

import torch

from training import common, data, tokenizer, train
from training.model import build, sizes

from . import transform

VARIANTS = ("sat", "dynamic", "no_value")


def recipe(size):
    path = common.HERE / "configs" / f"qwen3-{size}.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _records(tok):
    # Encode a handful of release records in memory. data.encode would write
    # a split cache to training/checkpoints.
    rows = []
    for lang in ("en", "uk"):
        for i, text in enumerate(common.records(lang, "train")[:2]):
            enc = tok.encode(text, add_special_tokens=False)
            rec = data.Record(lang, "train", i, text, enc.ids, [s for s, _ in enc.offsets])
            rows.append(data.answered(rec))
    return rows


def smoke():
    seed = 7
    cfg = recipe("4xs")
    t = dict(cfg["train"], batch=1)
    tok = tokenizer.load("bpe8k-d0.25.0-chat-digits")
    eos = data.eos_id(tok)
    records = _records(tok)
    results = {}
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        for arm in ("main", *VARIANTS):
            model = build(cfg, tok.get_vocab_size(), eos, seed)
            if arm != "main":
                model = transform(model, arm)
            opt = train.optimizer_of(model, t)
            metrics = Path(tmp) / f"{arm}.jsonl"
            steps, tokens = train.chat_phase(
                model, opt, records, tok, eos, cfg["model"]["context"], seed, 1, t,
                lambda step: train.lr_at(step, 1, t), metrics, 0, 0., 0,
            )
            row = json.loads(metrics.read_text(encoding="utf-8"))
            results[arm] = dict(steps=steps, tokens=tokens, initial_loss=row["loss"],
                                parameters=sizes(model)["total"],
                                updated=all(bool(torch.count_nonzero(layer.gate))
                                            for layer in model.model.layers))
    return results


if __name__ == "__main__":
    print(json.dumps(smoke(), indent=2, allow_nan=False))
