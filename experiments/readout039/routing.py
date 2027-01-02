"""Measure how often the frozen gates actually reuse a block, without changing any weights."""
from collections import Counter
import json
import sys
import torch

from experiments.readout039 import ablate, run
from training import common


@torch.no_grad()
def main(size, arm):
    assert arm in ("vg81", "twice")
    folder = run.RESULTS / f"{size}-{arm}"
    meta = json.loads((folder / "input.json").read_bytes())
    net = run.candidate(meta["configs"][size], meta["vocab"], meta["eos"], meta["seed"], arm).eval()
    weights = folder / "weights.pt"
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    ids, targets, indices = ablate.batches()
    check = json.loads((run.HERE / "ablation" / (size+".json")).read_bytes())
    assert check["rows"] == indices
    slots = net.config.delta_slots
    counts = Counter()
    gates = []

    def collect(module, args, score):
        gates.append(score.squeeze(-1).float().sigmoid() > .5)

    hook = net.model.refine.score.register_forward_hook(collect)
    try:
        for x, y in zip(ids.split(8), targets.split(8), strict=True):
            gates.clear()
            net.model(input_ids=x, use_cache=False)
            last = gates[-1]
            assert len(gates) == (1 if arm == "vg81" else 2)
            first = torch.zeros_like(last) if arm == "vg81" else gates[0]
            counts.update(tokens=x.numel(), first=int(first.sum()), last=int(last.sum()),
                          both=int((first & last).sum()), targets=int((y != -100).sum()),
                          first_on_targets=int(first[:, :-1][y != -100].sum()),
                          last_on_targets=int(last[:, :-1][y != -100].sum()))
    finally:
        hook.remove()
    assert counts["targets"] == 13612
    widths = [net.config.ffn_widths[i] for i in slots]
    macs = 3 * net.config.hidden_size * (counts["first"] * widths[0] + counts["last"] * widths[1])
    record = dict(weights=common.sha256(weights), sample=check["sample"], slots=list(slots),
                  widths=widths, counts=dict(counts), extra_geglu_macs_per_token=macs/counts["tokens"])
    dst = run.HERE / "routing" / (folder.name+".json")
    dst.parent.mkdir(exist_ok=True)
    run.dump(dst, record)
    print(folder.name, [round(counts[k]/counts["tokens"], 3) for k in ("first", "last", "both")],
          round(macs/counts["tokens"]), flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        main(*job.split("-"))
