"""Select real, paired vg8 inputs from the frozen 0.39.0 screen."""
import hashlib
from pathlib import Path
import torch

HOME = Path("training/checkpoints")
SOURCE = HOME / "_refine039_sample"


def main():
    digest = hashlib.sha256()
    data = torch.load(SOURCE / "epoch1.pt", weights_only=True, map_location="cpu")
    for group in (data, torch.load(SOURCE / "chat.pt", weights_only=True, map_location="cpu")):
        for t in group:
            digest.update(t.numpy().tobytes())
    assert digest.hexdigest() == "9df90c8b3950bfcaf7d5016f5b3a2168591f4d77844f522893ce69d63e00e55a"
    counts = data[2].view(-1, 32).sum(1) // 4
    indices = []
    for books, take in ((4, 11), (3, 6), (5, 1)):
        indices.extend(torch.where(counts == books)[0].tolist()[:take])
    order = [indices[0], indices[11], indices[17]] + sorted(indices[1:11]+indices[12:17])
    print(order, counts[order].tolist())
    rows = tuple(t.view(-1, 32, *t.shape[1:])[order].contiguous() for t in data)
    print([x.shape for x in rows])
    torch.save(rows, HOME / "compile039.pt")


if __name__ == "__main__":
    main()
