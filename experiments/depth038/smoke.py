"""Exercise all measured branches without renting a GPU."""
import tomllib
from pathlib import Path
import torch
from experiments.depth038.run import ARMS, candidate, cases, generation_check, train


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
            assert len(c.delta_slots) == 2
            assert (net.model.binding is not None) == (arm == "binding")
            assert (net.model.refine is not None) == (arm == "refine")
            assert (net.model.layers[-1].anchor_router is not None) == (arm == "bridge")
            if size != "s":
                continue
            with torch.no_grad():
                for layer in net.model.layers:
                    layer.taps.normal_(0, .1)
                if net.model.binding is not None:
                    net.model.binding.out.weight.normal_(0, .02)
                for layer in net.model.layers:
                    if layer.anchor_router is not None:
                        layer.anchor_router.weight.normal_(0, .02)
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
