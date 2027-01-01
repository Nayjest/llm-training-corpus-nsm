"""Exercise all measured branches without renting a GPU."""
import tomllib
from pathlib import Path
import torch
from experiments.vg7lab.run import ARMS, candidate, cases, generation_check, train


def smoke():
    cases()
    for size in "sml":
        cfg = tomllib.loads(Path(f"training/configs/{size}-c-e10.toml").read_text(encoding="utf-8"))
        for arm in ARMS:
            net = candidate(cfg, 8192, 0, 0, arm)
            c = net.config
            if arm == "vg61":
                baseline = train.sizes(net)["total"]
            assert .999 * baseline <= train.sizes(net)["total"] <= baseline
            print(size, arm, c.delta_slots, train.sizes(net)["total"], flush=True)
            assert len(c.delta_slots) == (3 if arm == "triple" else 2)
            assert all(layer.unrotated == (arm == "unrotated") for layer in net.model.layers if layer.edit is not None)
            assert all((layer.ffn_taps is not None) == (arm == "ffn") for layer in net.model.layers)
            if size != "s":
                continue
            with torch.no_grad():
                for layer in net.model.layers:
                    layer.taps.normal_(0, .1)
                    if layer.ffn_taps is not None:
                        layer.ffn_taps.normal_(0, .1)
            ids = torch.randint(1, 8192, (2, 35))
            net(ids, labels=ids, use_cache=False).loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
            check = generation_check(net, 0)
            assert check["top1"] == 12 and max(check["relative"]) < .001, check
            with torch.no_grad():
                for style in ("dynamic", "static"):
                    a = net.generate(ids, attention_mask=torch.ones_like(ids), min_new_tokens=3, max_new_tokens=3,
                                     do_sample=False, use_cache=True, cache_implementation=style, pad_token_id=0)
                    b = net.generate(ids, attention_mask=torch.ones_like(ids), min_new_tokens=3, max_new_tokens=3,
                                     do_sample=False, use_cache=False, pad_token_id=0)
                    assert torch.equal(a, b), (arm, style)


if __name__ == "__main__":
    smoke()
