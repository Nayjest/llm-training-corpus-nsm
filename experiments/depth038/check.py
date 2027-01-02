"""Exercise masked optimizer steps, compilation, routing and cache isolation on CPU."""
import gc
import hashlib
import json
from pathlib import Path
import tomllib

import torch

from experiments.depth038 import run
from training import common, tokenizer


def inputs():
    assert common.stats()["version"] == "0.38.0"
    name = "bpe8k-de-en-es-fr-pl-uk-whole-d0.38.0-chat-digits"
    tok = tokenizer.load(name)
    eos = run.data.eos_id(tok)
    rows = []
    for lang in ("de", "en", "es", "fr", "pl", "uk"):
        tokens = [eos]
        for record in common.records(lang, "train"):
            tokens.extend(tok.encode(record, add_special_tokens=False).ids)
            tokens.append(eos)
            if len(tokens) >= 96:
                break
        rows.append(tokens[:96])
    return torch.tensor(rows), eos


@torch.no_grad()
def functional(net, ids, eos):
    net.eval()
    full = net(ids, use_cache=False).logits
    prefix = net(ids[:, :51], use_cache=False).logits
    torch.testing.assert_close(prefix, full[:, :51], rtol=2e-4, atol=1e-5)
    alone = net(ids[:1], use_cache=False).logits
    torch.testing.assert_close(alone, full[:1], rtol=2e-4, atol=1e-5)
    # Padding must not change any decision for the real tokens.
    padded = torch.nn.functional.pad(ids[:2], (9, 0), value=eos)
    mask = torch.ones_like(padded)
    mask[:, :9] = 0
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    left = net(padded, attention_mask=mask, position_ids=positions, use_cache=False).logits[:, 9:]
    torch.testing.assert_close(left, full[:2], rtol=2e-4, atol=1e-5)
    net.train()
    dense = net(ids, use_cache=False).logits
    torch.testing.assert_close(dense, full, rtol=2e-4, atol=1e-5)
    cache = run.generation_check(net, eos)
    assert cache["top1"] == 12 and max(cache["relative"]) < .001
    return max(cache["relative"])


def check(size, arm, ids, eos):
    cfg = tomllib.loads(Path(f"training/configs/{size}-c-e10.toml").read_text("utf8"))
    net = run.candidate(cfg, 8192, eos, 0, arm).train()
    t = dict(cfg["train"], batch=len(ids), lr=.0001)
    opt = run.train.optimizer_of(net, t)
    decoder = net.model
    if size == "s":
        # Capture the fixed-shape path without CUDA or external compilers.
        decoder = torch.compile(decoder, backend="eager", fullgraph=True, dynamic=False)
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[:, :21] = False
    for _ in range(2):
        loss, count = run.train.text_step(net, decoder, ids, t, eos, mask)
        assert count.item() == 450 and torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        torch.nn.utils.clip_grad_norm_(net.parameters(), t["clip"])
        if arm == "binding" and _ == 1:
            assert all(p.grad.abs().sum() > 0 for p in net.model.binding.parameters())
        if arm == "refine":
            assert net.model.refine.score.weight.grad.abs().sum() > 0
        if arm == "bridge":
            assert all(layer.anchor_router.weight.grad.abs().sum() > 0
                       for layer in net.model.layers if layer.anchor_router is not None)
        opt.step()
        opt.zero_grad(set_to_none=True)
    err = functional(net, ids, eos)
    return dict(params=run.train.sizes(net)["total"], max_cache_rel=err, targets_per_step=int(count))


def main():
    ids, eos = inputs()
    results = dict(dataset=common.stats()["version"], input_sha256=hashlib.sha256(ids.numpy()).hexdigest(),
                   torch=torch.__version__, sizes={})
    for size in "sml":
        rows = results["sizes"][size] = {}
        for arm in run.ARMS:
            print("checking", size, arm, flush=True)
            rows[arm] = check(size, arm, ids, eos)
            baseline = rows["vg61"]["params"]
            assert .999 * baseline <= rows[arm]["params"] <= baseline
            gc.collect()
    dest = common.CHECKPOINTS / "depth038-cpu.json"
    dest.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print("PASS", dest)


if __name__ == "__main__":
    main()
