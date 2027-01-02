"""Which part of the frozen control helps on unused chat rows? No parameter updates."""
import hashlib
import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

from experiments.readout039 import run
from training import common


def batches():
    src = common.CHECKPOINTS / "_refine039_screen" / "chat.pt"
    ids, targets = torch.load(src, map_location="cpu", weights_only=True)
    xs, ys = torch.load(run.DEST/"chat.pt", map_location="cpu", weights_only=True)
    # Omit every packed input that appears in the sampled chat phase.
    seen = {row.numpy().tobytes() for row in xs}
    valid = []
    for i, row in enumerate(ids):
        key = row.numpy().tobytes()
        if key not in seen and (targets[i] != -100).any():
            valid.append(i)
            seen.add(key)
    assert len(valid) >= 128 and len(xs) == len(ys) == 4000
    idx = torch.tensor(valid)[(2*torch.arange(128)+1)*len(valid)//256]
    return ids[idx].long(), targets[idx].long(), idx.tolist()


@torch.no_grad()
def score(net, x, y):
    loss, good, starts, good_starts, total = 0., 0, 0, 0, 0
    pred = []
    for ids, labels in zip(x.split(8), y.split(8), strict=True):
        keep = labels != -100
        first = keep & ~F.pad(keep[:,:-1], (1,0))
        out = net.model(input_ids=ids, use_cache=False).last_hidden_state
        logits = net.lm_head(out[:,:-1][keep]).float()
        guess = logits.argmax(-1)
        right = guess == labels[keep]
        pred.append(guess)
        loss += float(F.cross_entropy(logits, labels[keep], reduction="sum"))
        total += len(right)
        good += int(right.sum())
        starts += int(first.sum())
        good_starts += int((first[keep] & right).sum())
    return dict(nll=loss/total, correct=good, total=total,
                first_correct=good_starts, first_total=starts), torch.cat(pred)


def main(size, folder, dst):
    meta = json.loads((folder/"input.json").read_bytes())
    assert meta["inputs_sha"] == "9df90c8b3950bfcaf7d5016f5b3a2168591f4d77844f522893ce69d63e00e55a"
    net = run.candidate(meta["configs"][size], 8192, 0, 0, "vg81").eval()
    weights = folder/"weights.pt"
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    x, y, indices = batches()
    h = hashlib.sha256(x.numpy().tobytes()+y.numpy().tobytes()).hexdigest()
    result = dict(size=size, weights=common.sha256(weights), rows=indices, sample=h, scores={})
    ref, binding = net.model.refine, net.model.binding
    for mode in ("full","no_binding","no_refine","neither"):
        net.model.refine = ref if mode in ("full","no_binding") else None
        net.model.binding = binding if mode in ("full","no_refine") else None
        stats, pred = score(net,x,y)
        if mode == "full":
            base = pred
        stats["different"] = int((pred!=base).sum())
        result["scores"][mode] = stats
        print(size,mode,stats,flush=True)
    dst.parent.mkdir(exist_ok=True,parents=True)
    run.dump(dst, result)


if __name__ == "__main__":
    previous = "--previous" in sys.argv
    for size in (x for x in sys.argv[1:] if x != "--previous"):
        assert size in ("s","m","l")
        folder = (common.CHECKPOINTS/"refine039-weights"/(size+"-combined") if previous else
                  run.RESULTS/(size+"-vg81"))
        group = "previous" if previous else "ablation"
        main(size, folder, run.HERE/group/(size+".json"))
