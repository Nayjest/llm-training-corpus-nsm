"""CPU check against the averaged state dict saved immediately before generation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch

from experiments.vg4lab import run
from experiments.vg4next.combo import HERE, candidate, check


@torch.no_grad()
def validate(size, weights):
    dest = HERE / "results" / size / (size + "-combo")
    meta = json.loads((dest / "input.json").read_bytes())
    check(meta)
    assert json.loads((dest / "cache_fix.json").read_bytes())["recurrent_history"]
    net = candidate(meta["configs"][size], meta["vocab"], meta["eos"], 0, "combo")
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    net.eval()
    assert run.train.sizes(net)["total"] == json.loads((dest / "done.json").read_bytes())["params"]
    taps = torch.stack([b.taps[1:].float().norm() for b in net.model.layers])
    assert taps.isfinite().all() and (taps > 0).all()
    generator = torch.Generator().manual_seed(7)
    ids = torch.randint(1, meta["vocab"], (4, 99), generator=generator)
    mask = torch.ones_like(ids)
    for i, n in enumerate((0, 3, 12, 31)):
        ids[i, :n] = meta["eos"]
        mask[i, :n] = 0
    prefill = net(ids[:, :-5], attention_mask=mask[:, :-5], use_cache=True)
    cache = prefill.past_key_values
    errors, agreement = [], []
    for end in range(ids.size(1)-4, ids.size(1)+1):
        output = net(ids[:, end-1:end], attention_mask=mask[:, :end], past_key_values=cache, use_cache=True)
        cache = output.past_key_values
        with_cache = output.logits[:, -1]
        direct = net(ids[:, :end], attention_mask=mask[:, :end], use_cache=False).logits[:, -1]
        errors.append(float((with_cache-direct).norm()/direct.norm()))
        agreement.extend((with_cache.argmax(-1) == direct.argmax(-1)).tolist())
    assert max(errors) < 1e-4 and all(agreement)
    with weights.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    result = dict(state_dict_sha256=digest, relative_l2=errors, matching_top_tokens=sum(agreement),
                  tested_tokens=len(agreement), previous_input_weight_norms=taps.tolist())
    run.dump(dest / "cache_test.json", result)
    print(size, max(errors), sum(agreement), len(agreement))


if __name__ == "__main__":
    size, path = sys.argv[1:]
    assert size in ("s", "m", "l")
    validate(size, Path(path))
