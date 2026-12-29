"""Check the extra candidates on a real packed 0.33.0 batch without training any more models."""
import gc
import hashlib
import json
from pathlib import Path
import tomllib

import torch

from training import common, data, model, tokenizer
from .full import TOKENIZER
from .layers import ARMS, adapt, loss_fn, future_mask


def inputs():
    cfg = tomllib.loads((common.HERE/"configs/qwen3-s-c-e10.toml").read_text(encoding="utf-8"))
    name = tokenizer.for_config(cfg, "0.33.0")
    assert common.sha256(common.TOKENIZERS/name/"tokenizer.json") == TOKENIZER
    tok = tokenizer.load(name)
    eos = data.eos_id(tok)
    rows = []
    for lang in cfg["data"]["languages"]:
        subset = common.records(lang, "train")[:24]
        rows.extend(data.fitting(data.encode(tok,lang,"train",texts=subset), 512))
    ids, _ = data.packed(rows, 512, eos, 0, 0, tok, cfg["data"]["layouts"])
    batch = ids[:2].contiguous().long()
    assert batch.shape == (2, 512)
    return batch, eos


def measure(s, arm, batch, eos):
    cfg = tomllib.loads((common.HERE / f"configs/qwen3-{s}-c-e10.toml").read_text(encoding="utf-8"))
    cfg["model"]["arch_version"] = 1
    net = adapt(model.build(cfg, 8192, eos, 0), arm).train()
    d = cfg["model"]["hidden_size"]
    loss, count = loss_fn(arm)(net, net.model, batch, len(batch), eos)
    assert torch.isfinite(loss) and count == (batch[:, 1:] >= 0).sum()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    net.zero_grad(set_to_none=True)
    net.eval()
    ids = batch[:1].masked_fill(batch[:1] < 0, eos)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        prefill = net(ids[:, :-1], use_cache=True, logits_to_keep=1)
        out = net(ids[:, -1:], use_cache=True, past_key_values=prefill.past_key_values, logits_to_keep=1)
        assert torch.isfinite(out.logits).all()
        kv = {}
        for layer in out.past_key_values.layers:
            for t in (layer.keys, layer.values):
                assert t.shape[-2] == 512 and t.dtype == torch.bfloat16
                storage = t.untyped_storage()
                kv[storage.data_ptr()] = storage.nbytes()
    assert sum(kv.values()) == 4*512*d*len(net.model.layers)
    return dict(size=s, variant=arm, parameters=model.sizes(net)["total"],
                layer_calls=len(net.model.layers), kv_bytes=sum(kv.values()), targets=count.item(),
                auxiliary_targets=future_mask(batch.masked_fill(batch<0,-100),eos).sum().item() if arm=="mtp" else 0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    batch, eos = inputs()
    rows = []
    for s in "sml":
        group = [measure(s,a,batch,eos) for a in ARMS]
        assert len({r["parameters"] for r in group}) == 1
        print(s, group[0]["parameters"], group[0]["kv_bytes"], group[-1]["kv_bytes"], flush=True)
        rows.extend(group)
        gc.collect()
    path = Path(__file__).with_name("footprint.json")
    path.write_text(json.dumps(dict(batch=hashlib.sha256(batch.numpy()).hexdigest(),rows=rows),
                               indent=2)+"\n",encoding="utf-8",newline="\n")
