"""Pack current C-e10 inputs once on CPU, without doing gradient updates or exporting a run."""
import inspect
import json
from pathlib import Path
import sys
import tempfile
import tomllib
from unittest.mock import patch

import torch

from training import train, common

SAMPLES = 208
DEST = common.CHECKPOINTS / "fused_inputs.pt"


class Packed(Exception):
    pass


def prepare():
    configs = {size: f"training/configs/qwen3-{size}-c-e10.toml" for size in "sml"}
    recipes = {size: tomllib.loads(Path(path).read_text(encoding="utf-8")) for size, path in configs.items()}
    for cfg in recipes.values():
        assert cfg["model"]["context"] == 512
        assert {k: v for k, v in cfg.items() if k not in ("name", "model")} == {
            k: v for k, v in recipes["s"].items() if k not in ("name", "model")}
    result = dict(configs=recipes, seed=0, dataset=common.stats()["version"])
    texts, masks = [], []

    def collect(epoch, seqs, keep, counts, eos, tok, info):
        assert len(seqs) >= 672 and tok.get_vocab_size() < 32768
        n = 32 * (SAMPLES // len(counts) + int(epoch <= SAMPLES % len(counts)))
        texts.append(seqs[:n].short().clone())
        masks.append(torch.ones_like(seqs[:n], dtype=torch.bool) if keep is None else keep[:n].bool().clone())
        result.update(counts=counts, eos=eos, vocab=tok.get_vocab_size(), tokenizer=info["tokenizer"])
        print("packed", epoch, len(seqs), n, flush=True)

    def capture(*args, **kwargs):
        bound = inspect.signature(chat).bind(*args, **kwargs)
        bound.apply_defaults()
        kw = bound.arguments
        names = inspect.signature(train.chat_batches).parameters
        options = {k: kw[k] for k in names if k in kw}
        options["batch_size"] = kw["t"]["batch"]
        batches = list(train.chat_batches(**options))
        assert len(batches) >= SAMPLES and options["padding"] is not None
        result.update(text=torch.cat(texts), mask=torch.cat(masks), chat_steps=len(batches),
                      ids=torch.cat([x.short() for x, _, _ in batches[:SAMPLES]]),
                      targets=torch.cat([y.short() for _, y, _ in batches[:SAMPLES]]),
                      contrast=options["padding"].report(), instructions=options["instruction_stats"],
                      chat_lr=kw["lr_at"](0))
        assert result["text"].shape == result["ids"].shape == (32*SAMPLES, 512)
        DEST.parent.mkdir(parents=True, exist_ok=True)
        for name, value in result.items():
            if not torch.is_tensor(value):
                result[name] = json.loads(json.dumps(value))
        tmp = DEST.with_suffix(".tmp")
        torch.save(result, tmp)
        tmp.replace(DEST)
        print("saved", DEST, DEST.stat().st_size, common.sha256(DEST), flush=True)
        raise Packed()

    chat = train.chat_phase
    with tempfile.TemporaryDirectory() as tmp, patch.object(train, "RUNS", Path(tmp)/"runs"), \
            patch.object(train, "CHECKPOINTS", Path(tmp)/"checkpoints"), \
            patch.object(train, "chat_phase", capture), patch.object(sys, "argv", ["collect", configs["s"], "--cpu"]):
        try:
            train.main(collect=collect)
        except Packed:
            return
        raise RuntimeError("no chat batches")


if __name__ == "__main__":
    prepare()
