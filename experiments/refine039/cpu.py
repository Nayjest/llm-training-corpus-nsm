"""Audit cache equivalence on all returned full-precision weights, before archiving."""
import hashlib
import torch

from experiments.refine039 import analyze, run


def main():
    for final in sorted(analyze.ROOT.glob("*/*/done.json")):
        folder = final.parent
        weights = folder/"weights.pt"
        if not weights.exists() or (folder/"cpu.json").exists():
            continue
        meta = analyze.read(folder/"input.json")
        size, arm = folder.name.split("-")
        model = run.candidate(meta["configs"][size], meta["vocab"], meta["eos"], meta["seed"], arm)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        assert all(torch.isfinite(p).all() for p in model.parameters())
        result = run.generation_check(model, meta["eos"])
        with weights.open("rb") as f:
            result.update(weights_sha256=hashlib.file_digest(f, "sha256").hexdigest())
        run.dump(folder/"cpu.json", result)
        print(folder.name, max(result["relative"]), result["top1"], flush=True)
        del model


if __name__ == "__main__":
    main()
