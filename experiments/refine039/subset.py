"""Take evenly spaced complete batches from a cached one-epoch pack, before any model runs."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from training import common


def subset(source: Path, dest: Path, steps: int):
    original = json.loads((source / "meta.json").read_bytes())
    assert original["dataset"] == "0.39.0" and len(original["counts"]) == 1
    assert source.resolve() != dest.resolve()
    batch = original["configs"]["s"]["train"]["batch"]
    assert all(c["train"]["batch"] == batch for c in original["configs"].values())
    assert 2500 <= steps <= original["counts"][0]
    chat_steps = round(.05 * steps)
    dest.mkdir(parents=True, exist_ok=True)
    inputs, full = hashlib.sha256(), hashlib.sha256()
    stats = {}
    for filename, n in [("epoch1.pt", steps), ("chat.pt", chat_steps)]:
        ids, mask, *flags = torch.load(source / filename, weights_only=True, map_location="cpu")
        full.update(ids.numpy())
        full.update(mask.numpy())
        for flag in flags:
            full.update(flag.numpy())
        # Chat targets are shifted by one token. Text masks cover all positions.
        assert mask.shape == (len(ids), ids.shape[1] - int(filename == "chat.pt"))
        assert n <= len(ids) // batch
        # Midpoints of equal intervals keep the source order, including late consolidation.
        batches = (2 * torch.arange(n) + 1) * (len(ids)//batch) // (2*n)
        assert torch.all(batches[1:] > batches[:-1])
        idx = (batches[:, None] * batch + torch.arange(batch)).flatten()
        xs = ids.index_select(0, idx)
        ys = mask.index_select(0, idx)
        stats[filename] = dict(source_rows=len(ids), selected_rows=len(xs),
                               batch_ids_sha256=hashlib.sha256(batches.numpy()).hexdigest())
        inputs.update(xs.numpy())
        inputs.update(ys.numpy())
        selected = []
        if filename == "epoch1.pt":
            long = flags[0].index_select(0, idx)
            assert all(int(rows.sum()) % 4 == 0 for rows in long.split(batch))
            inputs.update(long.numpy())
            selected.append(long)
            stats[filename]["long_sequences"] = int(long.sum()) // 4
        torch.save((xs, ys, *selected), dest / filename)
    assert full.hexdigest() == original["inputs_sha"]
    meta = {k:v for k,v in original.items() if k not in ("contrast", "instructions")}
    meta["sampling"] = dict(method="even midpoint batches", inputs=stats, source_sha256=full.hexdigest(),
                            source_steps=original["counts"][0], source_chat_steps=original["chat_steps"])
    meta.update(long_sequences=stats["epoch1.pt"]["long_sequences"], inputs_sha=inputs.hexdigest(), counts=[steps], chat_steps=chat_steps)
    tmp = dest / "meta.tmp"
    tmp.write_text(json.dumps(meta, allow_nan=False), encoding="utf-8")
    tmp.replace(dest / "meta.json")
    print("sampled", steps, chat_steps, meta["inputs_sha"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", type=int)
    args = parser.parse_args()
    subset(common.CHECKPOINTS / "_refine039_screen", common.CHECKPOINTS / "_refine039_sample", args.steps)
