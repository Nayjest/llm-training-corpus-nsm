"""Seeded, paired decoder checks. Use no GPU and fit no weights."""
import hashlib
import json
from pathlib import Path
import tomllib

import torch

from experiments.readout039.candidates import ARMS, candidate, train


def fingerprint(net):
    h = hashlib.sha256()
    for key, x in net.state_dict().items():
        h.update(key.encode())
        h.update(x.detach().numpy().tobytes())
    return h.hexdigest()


def check(net, arm):
    # Exercise Binding with a nonzero read. It normally starts as the identity.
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
        assert len(calls) == (2 if arm == "twice" else 1)
        hook.remove()
        b = net.model(input_ids=changed, use_cache=False).last_hidden_state
        torch.testing.assert_close(a[:, :-1], b[:, :-1], rtol=0, atol=0)
    decoder = torch.compile(net.model, fullgraph=True, dynamic=False, backend="eager")
    long = torch.tensor([False, True, True])
    loss, n = train.text_step(net, decoder, ids, {"batch": 3}, 0, long_rows=long, span=2)
    assert int(n) == 103 and torch.isfinite(loss)
    for p in (net.model.refine.score.weight, net.model.binding.out.weight, net.model.binding.key.weight):
        assert torch.isfinite(p.grad).all() and p.grad.abs().max().item() > 0
    return dict(loss=float(loss), max_cache=max(errors), max_prefix=prefix_error,
                grad=float(net.model.refine.score.weight.grad.norm()), calls=len(calls))


def main():
    report = {}
    for size in ("4xs", "s", "m", "l"):
        cfg = tomllib.loads(Path(f"training/configs/{size}{'' if size=='4xs' else '-c-e10'}.toml").read_text())
        record = report[size] = {}
        for arm in ARMS:
            torch.compiler.reset()
            net = candidate(cfg, 8192, 0, 0, arm)
            sha = fingerprint(net)
            if arm == "vg81":
                record.update(sha=sha, parameters=train.sizes(net)["total"],
                              later_blocks=len(net.model.layers)-1-net.config.delta_slots[-1])
            assert record["sha"] == sha
            record[arm] = check(net, arm)
            print(size, arm, record[arm], flush=True)
            del net
        if record["later_blocks"] == 0:
            assert size == "4xs" and record["vg81"] == record["early"]
        else:
            assert len({record[k]["loss"] for k in ARMS}) == len(ARMS)
    Path(__file__).with_name("cpu.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
