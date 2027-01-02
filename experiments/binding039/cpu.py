"""Seeded, paired decoder checks. Use no GPU and fit no weights."""
import hashlib
import json
from pathlib import Path
import tomllib

import torch

from experiments.binding039.candidates import ARMS, candidate, identical_core, train


def fingerprint(net):
    h = hashlib.sha256()
    for key, x in net.state_dict().items():
        h.update(key.encode())
        h.update(x.detach().numpy().tobytes())
    return h.hexdigest()


def check(net, arm):
    # Exercise Binding with a nonzero read. It normally starts as the identity.
    if net.model.binding is not None:
        net.model.binding.out.weight.detach().normal_(std=.02)
    gen = torch.Generator().manual_seed(7)
    ids = torch.randint(1, 200, (3, 35), generator=gen)
    changed = ids.clone()
    changed[:, -1] += 1
    mask = torch.ones_like(ids)
    mask[0, :3] = 0
    mask[1, :6] = 0
    net.eval()
    with torch.no_grad():
        direct = net(ids, attention_mask=mask, use_cache=False).logits
        other = net(changed, attention_mask=mask, use_cache=False).logits
        prefix_error = (direct[:, :-1]-other[:, :-1]).abs().max().item()
        assert prefix_error < 5e-6
        cache = net(ids[:, :-3], attention_mask=mask[:, :-3], use_cache=True).past_key_values
        errors = []
        for end in (33, 34, 35):
            step = net(ids[:, end-1:end], attention_mask=mask[:, :end], use_cache=True, past_key_values=cache)
            cache = step.past_key_values
            a, b = direct[:, end-1], step.logits[:, -1]
            errors.append((a-b).abs().max().item())
            assert torch.equal(a.argmax(-1), b.argmax(-1)) and errors[-1] < 2e-5
    net.train()
    calls = []
    hook = net.model.refine.register_forward_hook(lambda *_: calls.append(1))
    with torch.no_grad():
        a = net.model(input_ids=ids, use_cache=False).last_hidden_state
        assert len(calls) == 2
        hook.remove()
        b = net.model(input_ids=changed, use_cache=False).last_hidden_state
        torch.testing.assert_close(a[:, :-1], b[:, :-1], rtol=0, atol=0)
    decoder = torch.compile(net.model, fullgraph=True, dynamic=False, backend="eager")
    long = torch.tensor([False, True, True])
    loss, n = train.text_step(net, decoder, ids, {"batch": 3}, 0, long_rows=long, span=2)
    assert int(n) == 103 and torch.isfinite(loss)
    for p in (net.model.refine.score.weight, *(net.model.binding.parameters() if net.model.binding is not None else [])):
        assert torch.isfinite(p.grad).all() and p.grad.abs().max().item() > 0
    return dict(loss=float(loss), max_cache=max(errors), max_prefix=prefix_error,
                logits=hashlib.sha256(direct.numpy().tobytes()).hexdigest(),
                gradient=hashlib.sha256(net.model.refine.score.weight.grad.numpy().tobytes()).hexdigest(),
                grad=float(net.model.refine.score.weight.grad.norm()), calls=len(calls))


def main():
    report = {}
    for size in ("4xs", "s", "m", "l"):
        cfg = tomllib.loads(Path(f"training/configs/{size}{'' if size=='4xs' else '-c-e10'}.toml").read_text())
        record = report[size] = {}
        for arm in ARMS:
            torch.compiler.reset()
            net = candidate(cfg, 8192, 0, 0, arm)
            if arm == "vg9":
                base = candidate(cfg, 8192, 0, 0, "vg9")
                record["parameters"] = train.sizes(net)["total"]
            identical_core(net, base)
            record[arm] = dict(initial=fingerprint(net), **check(net, arm))
            print(size, arm, record[arm]["loss"], flush=True)
        assert record["vg9"]["initial"] == record["reread"]["initial"]
        for field in ("logits", "gradient"):
            assert len({record[k][field] for k in ARMS}) == len(ARMS), (field, size)
    Path(__file__).with_name("cpu.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
