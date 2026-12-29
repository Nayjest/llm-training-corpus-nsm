"""Count BF16 keys and values after decoding one token from a 511-token prefix."""
from pathlib import Path
import json

import torch

from training.model import sizes
from .inputs import recipe
from .layers import ARMS, candidate, cache_bytes, describe


@torch.inference_mode()
def measure(size, arm):
    cfg = recipe(size)
    model, base = candidate(cfg, cfg["data"]["vocab"], 0, 0, arm)
    model.eval()
    length = cfg["model"]["context"]
    ids = torch.arange(1, length + 1)[None, :]
    with torch.autocast("cpu", torch.bfloat16):
        cache = model(ids[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
        out = model(ids[:, -1:], use_cache=True, past_key_values=cache, logits_to_keep=1)
    if not torch.isfinite(out.logits).all():
        raise ValueError("nonfinite logits")
    storage, slots = {}, 0
    for layer in cache.layers:
        if layer.keys is None:
            continue
        slots += 1
        for tensor in (layer.keys, layer.values):
            assert tensor.shape[-2] == length and tensor.dtype == torch.bfloat16
            data = tensor.untyped_storage()
            storage[data.data_ptr()] = data.nbytes()
    actual = sum(storage.values())
    g = describe(model, arm)
    assert slots == g["kv_layers"]
    expected = 4 * length * g["width"] * g["layers"] // (2 if arm in ("gqa", "shared") else 1)
    if actual != expected or cache_bytes(cache) != expected:
        raise ValueError((actual, cache_bytes(cache), expected))
    return dict(size=size, arm=arm, parameters=sizes(model)["total"], baseline=base, geometry=g,
                batch=1, cached_tokens=length, dtype="bfloat16", kv_bytes=actual, slots=slots)


def main():
    rows = []
    torch.set_num_threads(1)
    for size in "sml":
        for arm in ARMS:
            r = measure(size, arm)
            print(size, arm, r["parameters"], r["kv_bytes"], flush=True)
            rows.append(r)
    target = Path(__file__).with_name("cache.json")
    target.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
