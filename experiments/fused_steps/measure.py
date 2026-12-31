"""Time the current training steps on identical packed data, same GPU and same seed."""
import copy
import json
import math
from pathlib import Path
import statistics
import time

import torch
from torch.nn import functional as F
from training import common, train
from experiments.fused_steps.kernel import Fused, triton

WARM = 8
ROUNDS = 10
STEPS = 20
OUT = Path("experiments/fused_steps/results")
INPUTS = common.CHECKPOINTS / "fused_inputs.pt"


def paired(rows):
    ratios = [r["fused"]["seconds"] / r["stock"]["seconds"] for r in rows]
    med = statistics.median(ratios)
    return dict(paired_time_pct=100*(med-1), paired_throughput_pct=100*(1/med-1),
                faster=sum(x < 1 for x in ratios), rounds=len(rows),
                first_pct=100*(statistics.median(ratios[::2])-1),
                second_pct=100*(statistics.median(ratios[1::2])-1),
                **{k: dict(median_ms=1000*statistics.median(r[k]["seconds"] for r in rows)/STEPS,
                           targets_per_sec=sum(r[k]["targets"] for r in rows)/sum(r[k]["seconds"] for r in rows),
                           mean_loss=sum(r[k]["loss"] * r[k]["targets"] for r in rows) /
                                     sum(r[k]["targets"] for r in rows)) for k in ("stock", "fused")})


def rel(out, ref):
    a, b = out.detach().float(), ref.detach().float()
    return float((a-b).norm()/b.norm().clamp_min(1e-12))


def probe(width):
    data = torch.randn(3, 73, 2*width, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(data[..., :width])
    g, u = data.float().requires_grad_().chunk(2, -1)
    ref = F.gelu(g)*u
    grads = torch.cat(torch.autograd.grad(ref, (g, u), dy.float()), dim=-1)
    x = data.clone().requires_grad_()
    out = Fused.apply(x)
    grad, = torch.autograd.grad(out, x, dy)
    diff = dict(output=rel(out, ref), gradient=rel(grad, grads))
    if not all(math.isfinite(x) and x < .005 for x in diff.values()):
        raise ValueError(f"numerical check failed for width {width}: {diff}")
    return diff


def inputs(data, phase, device):
    if phase == "text":
        return data["text"].long().to(device), data["mask"].to(device)
    return data["ids"].long(), data["targets"].long()


class Arm:
    def __init__(self, model, cfg, data, fused):
        self.model = model.train()
        self.device = train.device_of(model)
        if fused:
            for layer in model.model.layers:
                assert layer.geglu
                layer.fused_steps = True
        self.t, self.eos = cfg["train"], data["eos"]
        self.counts = data["counts"]
        self.total = sum(self.counts)
        self.chat_lr = data["chat_lr"]
        self.opt = train.optimizer_of(model, self.t)
        self.decoder = train.text_decoder(model, self.total)
        if self.device.type == "cuda" and self.decoder is model.model:
            raise RuntimeError("expected production Inductor training backend")

    def backward(self, tensors, phase, i):
        bs = self.t["batch"]
        a, b = [v[i*bs:(i+1)*bs] for v in tensors]
        lr = train.text_lr_at(i, self.total, self.t, self.counts) if phase == "text" else self.chat_lr
        for group in self.opt.param_groups:
            group["lr"] = lr
        if phase == "text":
            loss, count = train.text_loss(self.model, self.decoder, a, bs, self.eos, b)
        else:
            ids = a.to(self.device, non_blocking=True)
            targets = b.to(self.device, non_blocking=True)
            with train.autocast(self.device):
                hidden = self.model.model(input_ids=ids, use_cache=False).last_hidden_state
                keep = targets != -100
                logits = self.model.lm_head(hidden[:, :-1][keep]).float()
                loss = F.cross_entropy(logits, targets[keep])
            count = keep.sum()
        loss.backward()
        return loss.detach(), count

    def advance(self):
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.t["clip"])
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)


def check_step(arms, tensors, phase):
    # Before either optimizer advances, measure loss and the whole gradient from identical weights.
    (a, na), (b, nb) = [arm.backward(tensors, phase, 0) for arm in arms.values()]
    if int(na) != int(nb):
        raise ValueError("unmatched targets")
    left, right = [arm.model.parameters() for arm in arms.values()]
    sq, err = [], []
    for p, q in zip(left, right, strict=True):
        if p.grad is None or q.grad is None:
            raise ValueError("missing gradient")
        sq.append(p.grad.square().sum())
        err.append((p.grad-q.grad).square().sum())
    delta = float((sum(err)/sum(sq)).sqrt())
    report = dict(loss_stock=float(a), loss_fused=float(b), grad_relative_l2=delta, targets=int(na))
    if not (abs(float(a-b)) < .01 and 0 <= delta < .03):
        raise ValueError(str(report))
    for arm in arms.values():
        arm.opt.zero_grad(set_to_none=True)
    return report


def block(arm, tensors, phase, lo, hi):
    total_loss = torch.zeros((), dtype=torch.float64, device=arm.device)
    total_n = torch.zeros((), dtype=torch.long, device=arm.device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(lo, hi):
        loss, count = arm.backward(tensors, phase, i)
        arm.advance()
        if phase == "chat":
            count = int(count)  # This CPU readback is in the production chat loop.
        total_loss += loss.double()*count
        total_n += count
    torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    mean = float(total_loss/total_n)
    if not math.isfinite(mean):
        raise ValueError("nonfinite training loss")
    return dict(seconds=seconds, targets=int(total_n), loss=mean)


def measure(size, data):
    cfg = copy.deepcopy(data["configs"][size])
    train.prepare_text_schedule(cfg["train"], cfg["model"]["arch"], len(data["counts"]), None)
    model = train.build(cfg, data["vocab"], data["eos"], data["seed"]).cuda()
    if model.config.ffn_activation != "gelu" or model.config.attention_dropout:
        raise ValueError("expected standard vg2")
    dims = [model.config.intermediate_size, model.config.final_ffn_width]
    report = dict(widths={str(d): probe(d) for d in dims}, parameters=sum(p.numel() for p in model.parameters()))
    arms = {"stock": Arm(model, cfg, data, False), "fused": Arm(copy.deepcopy(model), cfg, data, True)}
    src = {phase: inputs(data, phase, "cuda") for phase in ("text", "chat")}
    for phase in ("text", "chat"):
        begin = time.perf_counter()
        check = check_step(arms, src[phase], phase)
        report[phase] = dict(check=check, setup_seconds=time.perf_counter()-begin)
        print(size, phase, "checks", report[phase], flush=True)
    for phase in ("text", "chat"):
        tensors = src[phase]
        for arm in arms.values():
            block(arm, tensors, phase, 0, WARM)
        rows = []
        for j in range(ROUNDS):
            first = WARM + j*STEPS
            order = ["fused", "stock"] if j%2 == 0 else ["stock", "fused"]
            row = {k: block(arms[k], tensors, phase, first, first+STEPS) for k in order}
            if row["stock"]["targets"] != row["fused"]["targets"]:
                raise ValueError("different supervision")
            rows.append(row)
        report[phase].update(rounds=rows, summary=paired(rows))
        print(size, phase, "summary", report[phase]["summary"], flush=True)
    return report


def read_inputs():
    data = torch.load(INPUTS, weights_only=True, map_location="cpu")
    assert data["dataset"] == common.stats()["version"]
    n = (WARM + STEPS*ROUNDS)*32
    assert data["text"].shape == data["mask"].shape == data["ids"].shape == (n, 512)
    assert data["targets"].shape == (n, 511)
    assert data["contrast"]["records"] > 0
    return data


def main():
    if triton is None or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native BF16 GPU and Triton required")
    data = read_inputs()
    torch.backends.cuda.matmul.allow_tf32 = True
    OUT.mkdir(exist_ok=True, parents=True)
    summary = dict(environment=common.environment(), triton=triton.__version__, git=common.git()["commit"],
                   input_sha256=common.sha256(INPUTS), dataset=data["dataset"], counts=data["counts"],
                   chat_steps=data["chat_steps"], contrast_records=data["contrast"]["records"],
                   instructions=data["instructions"], tokenizer=data["tokenizer"], seed=data["seed"],
                   warmup=WARM, steps=STEPS, rounds=ROUNDS)
    print(summary["environment"], flush=True)
    for size in "sml":
        print(size, "starting", flush=True)
        result = measure(size, data)
        out = OUT / (size+".json")
        out.with_suffix(".tmp").write_text(json.dumps({**summary, **result}, indent=2, allow_nan=False)+"\n")
        out.with_suffix(".tmp").replace(out)
        torch.compiler.reset()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
