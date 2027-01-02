"""Check cache, gradients and the equal-budget comparison before training."""
import json
from pathlib import Path
import tomllib

import torch

from experiments.refine039.candidates import candidate, train
from experiments.refine039.run import generation_check, cases


def check(size):
    cfg = tomllib.loads(Path(f'training/configs/{size}-c-e10.toml').read_text())
    ids = torch.randint(0, 8192, (2, 67), generator=torch.Generator().manual_seed(7))
    n = {}
    base = candidate(cfg, 8192, 0, 0, "vg7").train()
    n["vg7"] = train.sizes(base)["total"]
    fast = candidate(cfg, 8192, 0, 0, "fused").train()
    a, b = [m(ids, labels=ids, use_cache=False) for m in (base, fast)]
    torch.testing.assert_close(a.logits, b.logits, atol=0, rtol=0)
    a.loss.backward()
    b.loss.backward()
    for x, y in zip(base.parameters(), fast.parameters(), strict=True):
        torch.testing.assert_close(x.grad, y.grad, atol=0, rtol=0)
    del a, b, base, fast
    net = candidate(cfg, 8192, 0, 0, "combined").train()
    n["combined"] = train.sizes(net)["total"]
    assert n["vg7"] == n["combined"]
    out = net(ids, labels=ids, use_cache=False)
    out.loss.backward()
    binding = net.model.binding
    assert binding.out.weight.grad.norm() > 0
    assert net.model.refine.score.weight.grad.norm() > 0
    with torch.no_grad():
        binding.out.weight.normal_(std=.02)
    net.zero_grad(set_to_none=True)
    net(ids, labels=ids, use_cache=False).loss.backward()
    for p in binding.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
    stats = generation_check(net, 0)
    assert stats['top1'] == stats['tested'] and max(stats['relative']) < 1e-4
    with torch.no_grad():
        orig = net(ids, use_cache=False).logits
        changed = ids.clone()
        changed[:, -1] = 77
        mod = net(changed, use_cache=False).logits
        # Sparse eval can change GEMM size when the last token flips its route.
        error = float((orig[:, :-1]-mod[:, :-1]).abs().max())
        assert error < 5e-6 and torch.equal(orig[:, :-1].argmax(-1), mod[:, :-1].argmax(-1))
        net.train()
        dense_a = net(ids, use_cache=False).logits
        dense_b = net(changed, use_cache=False).logits
        torch.testing.assert_close(dense_a[:, :-1], dense_b[:, :-1], rtol=0, atol=0)
    if size == "s":
        net.train()
        dense = torch.compile(net.model, backend="eager", dynamic=False, fullgraph=True)
        a = dense(input_ids=ids, use_cache=False).last_hidden_state
        b = net.model(input_ids=ids, use_cache=False).last_hidden_state
        torch.testing.assert_close(a, b)
        a.sum().backward()
        with torch.no_grad():
            net.eval()
            mask = torch.ones_like(ids)
            mask[0, :10] = 0
            kwargs = dict(attention_mask=mask, num_beams=2, do_sample=False, max_new_tokens=4)
            expected = net.generate(ids, use_cache=False, **kwargs)
            for cache in ("dynamic", "static"):
                actual = net.generate(ids, use_cache=True, cache_implementation=cache, **kwargs)
                assert torch.equal(actual, expected)
    print(size, n, stats, flush=True)
    return dict(counts=n, cache=stats, sparse_prefix_error=error)


if __name__ == "__main__":
    cases()
    data = {s: check(s) for s in "sml"}
    Path(__file__).with_name("cpu.json").write_text(json.dumps(data, indent=2)+"\n")
