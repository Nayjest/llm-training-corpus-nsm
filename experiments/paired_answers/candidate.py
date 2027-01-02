"""Check the English release adapter with unseen events and person/size combinations."""

import hashlib
import json
import random
import sys

import torch

from experiments.paired_answers import changes, counts
from experiments.skill_unlock.run import BOS, EOS


def records(seed):
    """Use the proposed release adapter, drawing additional wordings until both sides are unique."""
    from nsm import cancellation_release

    data = {"train": [], "valid": [], "probe": []}
    seen = set()
    for i in range(250):
        for split, key, items in cancellation_release.groups("en", i):
            cap = 1536 if split == "train" else 512
            if len(data[split]) == cap:
                continue
            group = [item.text.rsplit("\n< ", 1) for item in items]
            inputs = {prompt for prompt, label in group}
            assert len(inputs) == 2
            if not inputs.isdisjoint(seen):
                continue
            seen.update(inputs)
            data[split].append(group)
        if all(len(data[s]) == n for s, n in (("train", 1536), ("valid", 512), ("probe", 512))):
            random.Random(seed).shuffle(data["train"])
            return data
    raise ValueError("Insufficient unique cancellation prompts")


def prepare(data, seed, device):
    words = sorted({w for group in data["train"] for prompt, _ in group for w in prompt.split()})
    labels = ["0.", "2.", "3.", "4.", "5."]
    vocab = {w: i + 4 for i, w in enumerate(labels + ["<"] + words)}

    def encode(prompt, label):
        return [BOS] + [vocab.get(w, 3) for w in prompt.split()] + [vocab["<"], vocab[label], EOS]

    encoded = {s: [[encode(*row) for row in g] for g in groups] for s, groups in data.items()}
    y = [seq[-2] for g in encoded["train"] for seq in g]
    random.Random(seed).shuffle(y)
    shuffled = [[seq[:-2] + [y.pop(), EOS] for seq in g] for g in encoded["train"]]
    held = {s: {"one": (512, 2, list(counts.batches(encoded[s], 32, device)))} for s in ("valid", "probe")}
    for arm, groups in (("direct", encoded["train"]), ("shuffled", shuffled)):
        yield arm, list(counts.batches(groups, 2, device)), held, len(vocab) + 4


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for arg in sys.argv[1:]:
        seed = int(arg)
        data = records(seed)
        hashes = {s: hashlib.sha256(json.dumps(rows).encode()).hexdigest() for s, rows in data.items()}
        result = dict(seed=seed, inputs=hashes, results={})
        for arm, batches, held, vocab in prepare(data, seed, "cuda"):
            stats = changes.train(seed, batches, held, vocab, "cuda")
            result["results"][arm] = stats
            print(seed, arm, stats["probe"], flush=True)
        (changes.OUT / f"release{seed}.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
