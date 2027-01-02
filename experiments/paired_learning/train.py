"""Short deterministic causal answer-LM pilot. Select E45 before any probe pass."""
import argparse
from collections import Counter
import json
import os
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file, load_file

from worlds import HERE, PLOTS, SEEDS, STEPS, BATCH, TRAIN, CHECKS, sha, signatures, read, write

ARMS = ("E40", "E41", "E42", "E43", "E44", "E45")
WIDTH, HEADS, LAYERS, LENGTH = 64, 4, 3, 23
LR = .002
ROLE_STEPS = 256


def treatment(name, choice=None):
    if name == "E45":
        return choice
    return dict(dense=name != "E40", paired=name in ("E42", "E43"), margin=name == "E43",
                roles=name == "E44")


def choose(valid):
    # One precommitted combination for all seeds. No threshold, probe or control used.
    return dict(dense=valid["E41"] >= valid["E40"], paired=True,
                margin=valid["E43"] > valid["E42"], roles=True)


def schedule(source, seed, settings):
    rng = np.random.default_rng(seed)
    # A common permutation across arms. Sparse gets twice as many setups for the singleton half.
    order = [rng.permutation(len(plot)) for plot in source]
    blocks, masks = [], []
    for plot, indices in zip(source, order, strict=True):
        half = TRAIN//4
        matching = plot[indices[:half]].reshape(-1, 2, 26)
        if settings["dense"]:
            other = plot[indices[half:2*half]].reshape(-1, 2, 26)
        else:
            singles = plot[indices[half:]].reshape(-1, 4, 2, 26)
            # One randomly selected branch of each extra world. Exactly half in each order.
            side = rng.permutation(np.arange(len(singles)) % 2)
            other = singles[np.arange(len(singles)), :, side].reshape(-1, 2, 26)
        blocks.extend((matching, other))
        masks.extend(([1]*len(matching), [int(settings["dense"])]*len(other)))
    rows = np.concatenate(blocks)
    mask = np.concatenate(masks)
    # Pair order and order within each pair are independent of labels.
    rng = np.random.default_rng(seed+100)
    perm = rng.permutation(len(rows))
    rows, mask = rows[perm], mask[perm]
    flip = rng.integers(2, size=len(rows)).astype(bool)
    rows[flip] = rows[flip, ::-1]
    rows = rows.reshape(-1, 26)
    if not settings["paired"]:
        # Shuffle over disjoint windows, exactly matching the paired arm's exposure in each.
        index = np.arange(len(rows)).reshape(-1, 32*BATCH)
        for window in index:
            rng.shuffle(window)
        rows = rows[index.ravel()]
        mask[:] = 0
    if settings["roles"]:
        # Two separate intermediate questions with the task carried by the final prompt token.
        first = rows[:ROLE_STEPS*BATCH]
        role = np.arange(len(first)) % 2
        first[:, 22] = 5+role
        first[:, 23] = first[np.arange(len(first)), 24+role]
        mask[:len(first)//2] = 0
    return rows[:, :24].reshape(STEPS, BATCH, 24), mask.reshape(STEPS, BATCH//2)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH*3))
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2*WIDTH), nn.GELU(),
                                nn.Linear(2*WIDTH, WIDTH))

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, HEADS, WIDTH//HEADS).permute(2, 0, 3, 1, 4).unbind()
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x+self.out(attn.transpose(1, 2).reshape(b, t, WIDTH))
        return x+self.ff(x)


class Model(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.emb = nn.Embedding(size, WIDTH)
        self.pos = nn.Parameter(torch.randn(LENGTH, WIDTH)*.4)
        self.blocks = nn.Sequential(*(Block() for _ in range(LAYERS)))
        self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, size))

    def forward(self, x):
        return self.head(self.blocks(self.emb(x)+self.pos)[:, -1])


def loss_fn(logits, labels, mask, weight):
    # Always execute the same kernels. Only E43 and a selected E45 can give the margin weight.
    gap = (logits[:, 1]-logits[:, 0]).reshape(-1, 2)
    direction = labels[::2].float()*2-1
    margin = F.softplus(-direction*(gap[:, 0]-gap[:, 1]))
    return F.cross_entropy(logits, labels)+weight*(margin*mask).sum()/mask.sum().clamp_min(1.)


def counts(correct):
    hit = correct.reshape(-1, 8)
    return dict(exact=int(hit.sum()), both=int(hit.reshape(-1, 2).all(axis=1).sum()),
                full=int(hit.all(axis=1).sum()), n=int(hit.size))


@torch.no_grad()
def evaluate(net, data, control=False):
    # The control swaps only the initial unordered list, keeping both final moves and the question.
    rows = data.reshape(-1, 26)[:, :24].copy()
    if control:
        rows[:, [2, 4]] = rows[:, [4, 2]]
    inputs = torch.as_tensor(rows[:, :23], device="cuda", dtype=torch.long)
    choices = torch.cat([net(chunk).argmax(-1) for chunk in inputs.split(256)]).cpu().numpy()
    hit = choices == rows[:, 23]
    result = counts(hit)
    result["plots"] = {p: counts(h) for p, h in zip(PLOTS, np.split(hit, 2), strict=True)}
    return result, choices.tolist()


def fit(data, seed, arm, settings, steps):
    torch.manual_seed(seed)
    net = Model(len(data["vocab"])).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.01, fused=True)
    rows, pairs = schedule(data["train"], seed, settings)
    train = torch.as_tensor(rows[:steps], device="cuda", dtype=torch.long)
    masks = torch.as_tensor(pairs[:steps], device="cuda", dtype=torch.float)
    log = {}
    weight = .5 if settings["margin"] else 0.
    for i, (batch, mask) in enumerate(zip(train.unbind(), masks.unbind(), strict=True), 1):
        opt.zero_grad(set_to_none=True)
        logits = net(batch[:, :23])
        loss = loss_fn(logits, batch[:, 23], mask, weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if i in CHECKS or i == steps:
            if not torch.isfinite(loss).item():
                raise ValueError(f"{arm} {seed} step {i}: invalid loss")
            score, predictions = evaluate(net, data["valid"])
            log[str(i)] = dict(score, loss=float(loss.detach()))
    history = dict(arm=arm, seed=seed, settings=settings, steps=steps,
                   params=sum(p.numel() for p in net.parameters()), positions=steps*BATCH*LENGTH,
                   answers=steps*BATCH, labels=Counter(map(int, rows[:steps, :, 23].ravel())),
                   checkpoints=log, valid=predictions)
    return net, history


def manifest():
    return dict(code={f: sha(HERE/f) for f in ("PLAN.md", "worlds.py", "train.py", "worlds.json")},
                seeds=list(SEEDS), batch=BATCH, steps=STEPS, checks=list(CHECKS), lr=LR)


def main(smoke):
    t0 = time.monotonic()
    assert read("manifest.json") == manifest()
    data = dict(np.load(HERE/"worlds.npz"))
    assert signatures(data) == read("worlds.json")["arrays"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    assert torch.cuda.mem_get_info()[0] >= 1800*2**20
    device = torch.cuda.get_device_name()
    print(device, torch.__version__, flush=True)
    if smoke:
        a, hist = fit(data, 11, "E43", treatment("E43"), 16)
        b, second = fit(data, 11, "E43", treatment("E43"), 16)
        assert hist == second and all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
        print("smoke + identical repeat", hist["params"], time.monotonic()-t0)
        return
    cache = HERE/"_weights"
    cache.mkdir(exist_ok=True)
    archive = {}
    chosen = None
    for arm in ARMS:
        if arm == "E45":
            valid = {a: sum(row["checkpoints"][str(STEPS)]["both"] for row in group)
                     for a, group in archive.items()}
            chosen = choose(valid)
            write("selection.json", dict(validation_pairs=valid, choice=chosen))
            print("validation selection", valid, chosen, flush=True)
        settings = treatment(arm, chosen)
        archive[arm] = []
        for seed in SEEDS:
            name = f"{arm}-{seed}"
            path = cache/f"{name}.safetensors"
            meta = cache/f"{name}.json"
            if meta.exists() and path.exists():
                row = read(meta)
                assert row["manifest"] == sha(HERE/"manifest.json") and row["weights"] == sha(path)
                assert row["settings"] == settings
            else:
                net, row = fit(data, seed, arm, settings, STEPS)
                save_file(net.state_dict(), str(path))
                row.update(weights=sha(path), manifest=sha(HERE/"manifest.json"))
                tmp = meta.with_suffix(".writing")
                tmp.write_text(json.dumps(row, allow_nan=False)+"\n", encoding="utf-8")
                tmp.replace(meta)
            archive[arm].append(row)
            print(name, "validation /1024", [c["exact"] for c in row["checkpoints"].values()],
                  "pairs /512", row["checkpoints"][str(STEPS)]["both"], round(time.monotonic()-t0, 1), flush=True)
    net = Model(len(data["vocab"])).cuda()
    for arm, group in archive.items():
        for row in group:
            path = cache/f"{arm}-{row['seed']}.safetensors"
            net.load_state_dict(load_file(str(path)))
            for tag in ("probe", "control"):
                stats, preds = evaluate(net, data["probe"], tag == "control")
                row[tag] = dict(stats, predictions=preds)
        print(arm, "probe", [(r["probe"]["exact"], r["probe"]["both"], r["probe"]["full"]) for r in group])
    write("results.json", dict(scores=archive, seconds=time.monotonic()-t0, torch=str(torch.__version__),
                               device=device, peak_mib=torch.cuda.max_memory_allocated()//2**20))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        if (HERE/"manifest.json").exists():
            assert read("manifest.json") == manifest()
        else:
            write("manifest.json", manifest())
    else:
        main(args.smoke)
