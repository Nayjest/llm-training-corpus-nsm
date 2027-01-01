"""Repeat the CUDA cache probe with identical probes and weights on CPU in FP32."""
import hashlib
import sys

import torch

from experiments.vg6lab import analyze, run


def check(size, arm):
    root = analyze.path(size, "vg5" if arm == "recur" else arm)
    out = analyze.path(size, arm)
    path = root / "weights.pt"
    meta = analyze.read(root / "input.json")
    cfg = meta['configs'][size]
    net = run.candidate(cfg, meta["vocab"], meta["eos"], meta["seed"], "vg5" if arm == "recur" else arm)
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    net.eval()
    if arm == "recur":
        net = run.recur.adapt(net)
    probe = run.generation_check(net, meta["eos"])
    with path.open('rb') as f:
        probe.update(torch=torch.__version__, weights_sha256=hashlib.file_digest(f, 'sha256').hexdigest())
    print(out.name, max(probe["relative"]), probe["top1"], flush=True)
    assert max(probe["relative"]) < .001 and probe["top1"] == probe["tested"] == 12
    run.dump(out / "cpu.json", probe)


if __name__ == "__main__":
    for size in "sml":
        for arm in [*run.ARMS, "recur"]:
            folder = analyze.path(size, arm)
            if "--partial" in sys.argv and (not (folder / "done.json").is_file() or (folder / "cpu.json").is_file()):
                continue
            check(size, arm)
