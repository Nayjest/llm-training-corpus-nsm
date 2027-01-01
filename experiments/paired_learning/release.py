"""Full release-text replay. Regenerate and verify the split against a pinned release."""
import argparse
from collections import Counter
import re
import subprocess
import time

import numpy as np
import train as t
from train import torch
from worlds import (HERE, PLOTS, SEEDS, STEPS, BATCH, CHECKS, Language, branch_release,
                    branches, sha, signatures, read, write)

TAG = "datasets-v0.37.0"
ARMS = ("E40", "E45")
EPOCH = 1024//BATCH
ALPHABET = [" No.", " Yes.", " First.", " Second.", "[Direct]", "[Item action?]",
            "[Target action?]", "[Pad]"]


def published():
    command = ["git", "show", TAG+":datasets/en/records.yaml"]
    text = subprocess.check_output(command, cwd=HERE).decode("utf-8")
    chunks = re.findall(r"(?ms)^- type: branch\n(.*?)(?=^- type: |\Z)", text)
    assert len(chunks) == 1152
    records = Counter()
    for chunk in chunks:
        split = chunk.splitlines()[0].split()[1]
        content = chunk.split("  text: |-\n")[1]
        records[split, "\n".join(line[4:] for line in content.splitlines())] += 1
    return records


def tokens(text):
    words = re.findall(r"\n| ?\w+| ?[^\w\s]", text)
    assert "".join(words) == text
    return words


def build():
    records = published()
    vocab = {word: i for i, word in enumerate(ALPHABET)}
    splits = {k: [] for k in ("train", "valid", "probe", "extra")}
    seen = set()

    def add(part, sides):
        assert len(sides) == 2 and not any(text in seen for text, _ in sides)
        seen.update(text for text, _ in sides)
        for pair in zip(*(qa for _, qa in sides), strict=True):
            assert pair[0][0] == pair[1][0] and pair[0][1] != pair[1][1]
            for (text, _), (question, answer) in zip(sides, pair, strict=True):
                story = text+"\n> "+question+"\n<"
                if part != "extra":
                    key = (part, story+" "+answer)
                    assert records[key] == 1
                    records[key] -= 1
                assert branch_release.solve("en", text, question) == answer
                _, objects, _, mapping = branch_release._read("en", text)
                assert branch_release.split(*(x.object for x in objects)) == ("probe" if part == "extra" else part)
                i, j = mapping[question]
                ids = [vocab.setdefault(word, len(vocab)) for word in tokens(story)]+[4]
                splits[part].append((ids, vocab[" "+answer], 2+i, 2+j))

    for part, _, _, matched in branch_release.draws("en", 0):
        add(part, [side for _, side in matched])
    assert not any(records.values())
    lang = Language.load("en")
    with np.load(HERE/"worlds.npz") as data:
        for plot, indices in zip(PLOTS, data["probe_salts"], strict=True):
            for n in indices:
                salt = f"pilot-40/{plot}/{n}"
                sides, why = branches.render(lang, [branches.draw(plot, o, salt) for o in ("XY", "YX")], salt)
                assert not why
                add("extra", sides)
    width = max(len(row[0]) for group in splits.values() for row in group)
    data = {"vocab": np.array(list(vocab))}
    for key, group in splits.items():
        data[key] = np.asarray([ids+[7]*(width-len(ids))+[len(ids), y, a, b]
                                for ids, y, a, b in group], np.int16)
    assert [len(data[k]) for k in splits] == [1024, 64, 64, 1024]
    return data


def freeze():
    data = build()
    previous = read("results.json")["scores"]
    selected = max(previous, key=lambda a: tuple(sum(r["checkpoints"][str(STEPS)][metric]
                                                      for r in previous[a]) for metric in ("both", "exact")))
    assert selected == ARMS[1] and read("selection.json")["choice"] == dict(
        dense=True, paired=True, roles=True, margin=False)
    info = dict(selected=selected, tag=TAG, arrays=signatures(data), width=data["train"].shape[1]-4,
                code={f: sha(HERE/f) for f in ("release.py", "RELEASE_PLAN.md", "train.py", "worlds.py")})
    if (HERE/"release_manifest.json").exists():
        assert read("release_manifest.json") == info
    else:
        write("release_manifest.json", info)
    np.savez_compressed(HERE/"release.npz", **data)
    print(info, flush=True)


def schedule(source, seed, arm):
    rng = np.random.default_rng(seed)
    blocks = []
    for epoch in range(STEPS//EPOCH):
        order = rng.permutation(len(source)//2)
        indices = order[:, None]*2+np.array([0, 1])
        indices ^= rng.integers(2, size=(len(order), 1))
        if arm == "E40":
            indices = np.random.default_rng(seed*100+epoch).permutation(indices.ravel())
        rows = source[indices.ravel()]
        if arm == "E45" and epoch < t.ROLE_STEPS//EPOCH:
            role = (order.repeat(2)+epoch) % 2
            select = np.arange(len(rows))
            rows[select, rows[:, -4]-1] = 5+role
            rows[:, -3] = rows[select, -2+role]
        blocks.append(rows)
    return np.concatenate(blocks).reshape(STEPS, BATCH, -1)


def predict(net, batch):
    # Causal attention cannot see the right padding.
    x = batch[:, :-4]
    hidden = net.blocks(net.emb(x)+net.pos)
    return net.head(hidden[torch.arange(len(x), device=x.device), batch[:, -4]-1])


@torch.no_grad()
def evaluate(net, data, role=None):
    rows = data.copy()
    if role is not None:
        rows[np.arange(len(rows)), rows[:, -4]-1] = 5+role
        rows[:, -3] = rows[:, -2+role]
    inputs = torch.as_tensor(rows, device="cuda", dtype=torch.long)
    preds = torch.cat([predict(net, x).argmax(-1) for x in inputs.split(128)]).cpu().numpy()
    return dict(t.counts(preds == rows[:, -3]), predictions=preds.tolist())


def fit(data, seed, arm):
    torch.manual_seed(seed)
    t.LENGTH = data["train"].shape[1]-4
    net = t.Model(len(data["vocab"])).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=t.LR, weight_decay=.01, fused=True)
    rows = schedule(data["train"], seed, arm)
    batches = torch.as_tensor(rows, device="cuda", dtype=torch.long)
    checkpoints, roles = {}, {}
    for i, batch in enumerate(batches.unbind(), 1):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(predict(net, batch), batch[:, -3])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if i in CHECKS:
            assert torch.isfinite(loss)
            checkpoints[str(i)] = dict(exact=evaluate(net, data["valid"])["exact"], loss=float(loss.detach()))
        if i == t.ROLE_STEPS:
            roles = {k: [evaluate(net, data[k], action) for action in (0, 1)] for k in ("train", "valid")}
    final = {k: evaluate(net, data[k]) for k in ("train", "valid", "probe", "extra")}
    return dict(seed=seed, arm=arm, params=sum(p.numel() for p in net.parameters()),
                checkpoints=checkpoints, roles=roles, positions=int(rows[:, :, -4].sum()),
                padding=int(STEPS*BATCH*t.LENGTH-rows[:, :, -4].sum()), answers=STEPS*BATCH,
                labels=Counter(map(int, rows[:, :, -3].ravel())), **final)


def run():
    data = dict(np.load(HERE/"release.npz"))
    frozen = read("release_manifest.json")
    assert signatures(data) == frozen["arrays"] and all(sha(HERE/k) == v for k, v in frozen["code"].items())
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    assert torch.cuda.mem_get_info()[0] >= 1800*2**20
    scores = {a: [] for a in ARMS}
    start = time.monotonic()
    for seed in SEEDS:
        for arm in ARMS:
            row = fit(data, seed, arm)
            scores[arm].append(row)
            print(seed, arm, [(row[k]["exact"], row[k]["both"], row[k]["full"])
                              for k in ("train", "valid", "probe", "extra")],
                  round(time.monotonic()-start, 1), flush=True)
            write("release_results.json", dict(scores=scores, seconds=time.monotonic()-start,
                  torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                  peak_mib=torch.cuda.max_memory_allocated()//2**20, manifest=sha(HERE/"release_manifest.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    if parser.parse_args().freeze:
        freeze()
    else:
        run()
