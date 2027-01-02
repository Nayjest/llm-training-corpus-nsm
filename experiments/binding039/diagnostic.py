"""On the frozen vg9 control, separate reading the rule, comparing two values, and applying it."""
import json
from pathlib import Path
import sys
import torch

from experiments.binding039 import run
from training import common, tokenizer, transfer_bench, train


def model(size, device):
    folder = run.HERE / "control" / size
    meta = json.loads((folder / "input.json").read_bytes())
    net = run.candidate(meta["configs"][size], meta["vocab"], meta["eos"], meta["seed"], "vg9")
    net.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu", weights_only=True))
    return net.to(device).eval(), tokenizer.load(meta["tokenizer"]["name"])


def probe(net, tok, path: Path, size, smoke=False):
    items = [r for r in transfer_bench.cases(smoke=smoke) if r["condition"] == "source"]
    path.mkdir(exist_ok=True, parents=True)
    bs = 8 if smoke else 32
    answers = transfer_bench.predict(net, tok, (r["prompt"] for r in items), bs)
    stats = transfer_bench.composition(net, tok, path / f"{size}-steps.jsonl.gz", items, answers, bs)
    stats["checkpoint"] = common.sha256(run.HERE / "control" / size / "weights.pt")
    run.dump(path / f"{size}-composition.json", stats)
    print(size, stats["calibrated"]["all"]["items"], flush=True)


if __name__ == "__main__":
    train.deterministic()
    for size in sys.argv[1:]:
        probe(*model(size, "cpu"), common.CHECKPOINTS / "binding039-smoke", size, smoke=True)
