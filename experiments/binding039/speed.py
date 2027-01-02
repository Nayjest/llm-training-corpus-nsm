"""One device, paired timing. No optimizer updates. Also check the archived vg9 controls."""
import gzip
import json
from statistics import median

import torch
from torch.nn import functional as F

from experiments.binding039 import diagnostic, run
from training import bench, common, train
from training.value_gated import Refine

OUT = run.RESULTS / "speed"


class DenseDecode(Refine):
    """Keep the original sparse prefill. Avoid two nonzero synchronizations per decode step."""
    def forward(self, x, block):
        if self.training or x.shape[1] != 1:
            return super().forward(x, block)
        z = block.ffn_norm(x)
        prob = self.score(z).float().sigmoid()
        gate, up = block.gate_up(z).chunk(2, dim=-1)
        update = prob * block.down(F.gelu(gate) * up)
        return x + torch.where(prob > .5, update.to(x.dtype), 0.)


def elapsed(call):
    start = run.now()
    call()
    return run.now() - start


def match(a, b, step, repeat):
    # First pair warms both code paths. Alternate first position on subsequent pairs.
    times = {a: [], b: []}
    for r in range(-1, repeat):
        for label in ((a, b) if r % 2 == 0 else (b, a)):
            t = elapsed(lambda: step(label))
            if r >= 0:
                times[label].append(t)
    return dict(times=times, speed=median(times[a])/median(times[b])-1)


def text(net):
    # Eager forward and backward on identical mixed-source 512-token rows.
    ids, mask, long = torch.load(run.DEST/"epoch1.pt", weights_only=True, map_location="cpu")
    batch = ids[~long][:32].long().cuda()
    valid = mask[~long][:32].cuda()
    assert batch.shape == (32, 512)
    net.train()

    def step(label):
        net.config.refine_both = label == "vg9"
        for _ in range(4):
            net.zero_grad(set_to_none=True)
            train.text_step(net, net.model, batch, {"batch": 32}, 0, valid)

    try:
        return match("vg81", "vg9", step, 6)
    finally:
        net.config.refine_both = True
        net.zero_grad(set_to_none=True)
        net.eval()


@torch.no_grad()
def decode(net, bs):
    ids = torch.randint(1, 8192, (bs, 96), generator=torch.Generator().manual_seed(7)).cuda()
    mask = torch.ones_like(ids)
    seqs = {}

    def step(label):
        net.model.refine.__class__ = Refine if label == "sparse" else DenseDecode
        with torch.autocast("cuda", dtype=torch.bfloat16):
            seqs[label] = net.generate(ids, attention_mask=mask, min_new_tokens=48, max_new_tokens=48,
                                       do_sample=False, use_cache=True, pad_token_id=0)

    scores = match("sparse", "dense", step, 6)
    scores["different_tokens"] = int((seqs["sparse"] != seqs["dense"]).sum())
    net.model.refine.__class__ = Refine
    return scores


def full(net, tok, size):
    items, prompts = run.cases()
    path = run.HERE / "control" / size / "answers.json.gz"
    with gzip.open(path, "rt", encoding="utf8") as f:
        control = json.load(f)
    assert control["prompts_sha256"] == run.digest(prompts)
    results, packets = {}, {}
    for label, cls in (("sparse", Refine), ("dense", DenseDecode)):
        net.model.refine.__class__ = cls
        t = run.now()
        a, e = bench.generate_chat(net, tok, tok.token_to_id(common.EOS), tok.token_to_id(common.END),
                                    prompts, batch=96)
        sec = run.now() - t
        packets[label] = list(zip(a, e, strict=True))
        results[label] = dict(seconds=sec, passed=bench.totals(bench.score(items, a, e))["all"]["passed"])
        with gzip.open(OUT / f"{size}-{label}.json.gz", "wt", encoding="utf8") as f:
            json.dump(dict(answers=a, ended=e, prompts_sha256=control["prompts_sha256"]), f)
    original = list(zip(control["answers"], control["ended"], strict=True))
    results["changed"] = sum(x != y for x, y in zip(*packets.values(), strict=True))
    results["archive_changes"] = sum(x != y for x, y in zip(packets["sparse"], original, strict=True))
    net.model.refine.__class__ = Refine
    return results


def main():
    train.deterministic()
    torch.backends.cuda.matmul.allow_tf32 = True
    OUT.mkdir(exist_ok=True, parents=True)
    results = {}
    for size in "sml":
        net, tok = diagnostic.model(size, "cuda")
        r = results[size] = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__)
        diagnostic.probe(net, tok, OUT, size)
        r["text"] = text(net)
        r["one"] = decode(net, 1)
        r["batch"] = decode(net, 32)
        r["chat"] = full(net, tok, size)
        run.dump(OUT/f"{size}.json", r)
        print(size, [round(r[k]["speed"], 4) for k in ("text", "one", "batch")], r["chat"], flush=True)
        del net
        torch.cuda.empty_cache()
    run.dump(OUT/"done.json", results)


if __name__ == "__main__":
    main()
