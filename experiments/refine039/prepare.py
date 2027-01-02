"""Pack current C-e10 inputs once on CPU, without doing gradient updates or exporting a run."""
import inspect
import os
import hashlib
import time
import json
from pathlib import Path
import sys
import tempfile
import tomllib
from unittest.mock import patch

import torch

from training import train, common

SCREEN = os.environ.get("NSM_SCREEN") == "1"
EPOCHS = 1 if SCREEN else 10
DEST = common.CHECKPOINTS / ("_refine039_screen" if SCREEN else "_refine039")


class Packed(Exception):
    pass


def prepare():
    configs = {size: f"training/configs/{size}-c-e10.toml" for size in "sml"}
    recipes = {size: tomllib.loads(Path(path).read_text(encoding="utf-8")) for size, path in configs.items()}
    for cfg in recipes.values():
        assert cfg["model"]["context"] == 512
        assert {k: v for k, v in cfg.items() if k not in ("name", "model")} == {
            k: v for k, v in recipes["s"].items() if k not in ("name", "model")}
    for cfg in recipes.values():
        cfg["train"]["epochs"] = EPOCHS
        train.prepare_text_schedule(cfg["train"], cfg["model"]["arch"], EPOCHS, None)
    result = dict(configs=recipes, seed=0, dataset=common.stats()["version"])
    start = time.monotonic()
    DEST.mkdir(parents=True, exist_ok=True)
    dig = hashlib.sha256()
    def save(name, *tensors):
        for t in tensors:
            dig.update(t.numpy())
        torch.save(tensors, DEST / name)

    def collect(epoch, seqs, keep, counts, eos, tok, info, long_rows):
        assert len(seqs) >= 672 and tok.get_vocab_size() < 32768
        mask = torch.ones_like(seqs, dtype=torch.bool) if keep is None else keep[:len(seqs)].bool().contiguous()
        assert mask.shape == seqs.shape and (len(seqs)+31)//32 == counts[epoch-1]
        assert long_rows.any() and len(long_rows) == len(seqs)
        assert all(int(rows.sum()) % 4 == 0 for rows in long_rows.split(32))
        result["long_sequences"] = int(long_rows.sum()) // 4
        save(f"epoch{epoch}.pt", seqs.short().contiguous(), mask, long_rows.contiguous())
        result.update(counts=counts, eos=eos, vocab=tok.get_vocab_size(), tokenizer=info["tokenizer"])
        print("packed", epoch, len(seqs), time.monotonic()-start, flush=True)

    def capture(*args, **kwargs):
        bound = inspect.signature(chat).bind(*args, **kwargs)
        bound.apply_defaults()
        kw = bound.arguments
        names = inspect.signature(train.chat_batches).parameters
        options = {k: kw[k] for k in names if k in kw}
        options["batch_size"] = kw["t"]["batch"]
        batches = list(train.chat_batches(**options))
        assert len(batches) == kw["target"] and options["padding"] is not None
        save("chat.pt", torch.cat([x.short() for x, _, _ in batches]),
             torch.cat([y.short() for _, y, _ in batches]))
        result.update(chat_steps=len(batches), contrast=options["padding"].report(),
                      instructions=options["instruction_stats"], chat_lr=kw["lr_at"](0),
                      inputs_sha=dig.hexdigest(), prepare_s=time.monotonic()-start)
        tmp = DEST / "meta.tmp"
        tmp.write_text(json.dumps(result))
        tmp.replace(DEST / "meta.json")
        print("saved", DEST, dig.hexdigest(), result["prepare_s"], flush=True)
        raise Packed()

    argv = ["collect", configs["s"], "--cpu"]
    if SCREEN:
        argv.extend(["--epochs", "1"])
    chat = train.chat_phase
    with tempfile.TemporaryDirectory() as tmp, patch.object(train, "RUNS", Path(tmp)/"runs"), \
            patch.object(train, "CHECKPOINTS", Path(tmp)/"checkpoints"), \
            patch.object(train, "chat_phase", capture), patch.object(sys, "argv", argv):
        try:
            train.main(collect=collect)
        except Packed:
            return
        raise RuntimeError("no chat batches")


if __name__ == "__main__":
    prepare()
