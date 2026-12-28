"""Interleaved train-step benchmark. No quality, inference or convergence claims."""
import argparse
from transformers.modeling_outputs import BaseModelOutputWithPast
from training.value_gated import ValueGatedDecoder, _rotary
import math
from pathlib import Path
import time

import numpy as np
import torch

from training import common, train
from training.model import build, sizes
from experiments.arch028.run import recipe
from .verify import check_layer, enable, transform, verify

ARMS = ("base", "shifts", "triton", "causal")
INPUT = Path("training/checkpoints/qkv-input.npy")
INPUT_SHA = "b157de7110181168ad6cee1dfbe5facaeefb443c6dab00effef63e76bc134269"
WARM = 100
BLOCK = 48
TOTAL = 2673


def sync(cuda):
    if cuda:
        torch.cuda.synchronize()
    return time.perf_counter()


class DenseDecoder(ValueGatedDecoder):
    """Scalar control with SDPA's native causal flag for dense text."""

    def forward(self, input_ids, use_cache=False):
        if use_cache or not self.training:
            raise ValueError("dense training only")
        x = self.embed_tokens(input_ids)
        positions = torch.arange(x.size(1), device=x.device)[None, :]
        phases = _rotary(positions, self.config.head_dim, self.config.rope_theta)
        first = None
        for depth, layer in enumerate(self.layers):
            x, first = layer(x, phases, None, None, depth, first)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(x))


def checked_compile(net, info):
    from torch._dynamo import lookup_backend
    inductor = lookup_backend("inductor")

    def compiler(gm, inputs):
        # Record actual Triton call sites in the compiled decoder graph.
        names = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
        events = [s for s in names if "triton_kernel_wrapper" in s or "qkv_study" in s]
        info["compiled_filter_calls"] = len(events)
        info["filter_ops"] = sorted(set(events))
        print("graph: filter calls", len(events), info["filter_ops"], flush=True)
        return inductor(gm, inputs)
    return torch.compile(net.model, backend=compiler, fullgraph=True, dynamic=False)


class Job:
    def __init__(self, cfg, arm, batch, cpu):
        self.cpu = cpu
        self.t = cfg["train"]
        self.net = build(cfg, 8192, 0, 0).train()
        if arm in ("shifts", "triton"):
            transform(self.net)
        if arm == "triton":
            enable(self.net)
        if arm == "causal":
            self.net.model.__class__ = DenseDecoder
        self.net.to(batch.device)
        self.info = {"parameters": sizes(self.net)["total"], "windows": []}
        if arm == "triton":
            self.info["projection_errors"] = check_layer(self.net, batch)
        self.opt = train.optimizer_of(self.net, self.t)
        self.decoder = (checked_compile(self.net, self.info) if not cpu and arm == "triton"
                        else train.text_decoder(self.net, TOTAL))
        self.info["compiled"] = self.decoder is not self.net.model
        if self.info["compiled"] == cpu:
            raise ValueError("unexpected training backend")

    def window(self, batches, start, count):
        cuda = not self.cpu
        if cuda:
            torch.cuda.reset_peak_memory_stats()
            allocated = torch.cuda.memory_allocated()
        losses, targets = [], []
        tic = sync(cuda)
        for i in range(start, start+count):
            for group in self.opt.param_groups:
                group["lr"] = train.lr_at(i, TOTAL, self.t)
            loss, n = train.text_loss(self.net, self.decoder, batches[i], self.t["batch"], 0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.t["clip"])
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            losses.append(loss.detach().double() * n)
            targets.append(n)
        elapsed = sync(cuda) - tic
        tokens = int(torch.stack(targets).sum())
        value = float(torch.stack(losses).sum()/tokens)
        if not math.isfinite(value):
            raise ValueError("nonfinite train loss")
        win = dict(first=start, steps=count, seconds=elapsed, loss=value, targets=tokens)
        if cuda:
            win["extra_memory"] = torch.cuda.max_memory_allocated() - allocated
        self.info["windows"].append(win)
        return win


def run(size, out, cpu):
    cfg = recipe(size)
    cfg["train"]["epochs"] = 1
    if cpu:
        cfg["train"]["batch"] = 2
    device = "cpu" if cpu else "cuda"
    if not cpu and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("native BF16 GPU required")
    torch.backends.cuda.matmul.allow_tf32 = True
    if common.sha256(INPUT) != INPUT_SHA:
        raise ValueError("wrong input data")
    raw = np.load(INPUT, allow_pickle=False)
    assert raw.shape == (32*(WARM+BLOCK*8), 512)
    data = raw[:6, :64].copy() if cpu else raw
    batches = torch.as_tensor(data, device=device, dtype=torch.long).split(cfg["train"]["batch"])
    out.mkdir(exist_ok=True, parents=True)
    file = out/"metrics.json"
    r = dict(complete=False, size=size, cpu=cpu, source=common.git()["commit"], input_sha=INPUT_SHA,
             environment=common.environment(), arms={}, order=[])
    if not cpu:
        import triton
        r["triton"] = triton.__version__

    def save():
        temp = file.with_suffix(".tmp")
        common.write_json(temp, r)
        temp.replace(file)

    print("checking filter", size, flush=True)
    r["checks"] = verify(device, 3*cfg["model"]["heads"])
    save()
    # Separate objects retain independent AdamW state across the timed windows.
    jobs = {}
    shift = "sml".index(size)
    for name in ARMS[shift:] + ARMS[:shift]:
        job = jobs[name] = Job(cfg, name, batches[0], cpu)
        r["arms"][name] = job.info
        print("warming", name, flush=True)
        w = job.window(batches, 0, 1 if cpu else WARM)
        print(name, "cold s", round(w["seconds"], 2), "loss", w["loss"], flush=True)
        save()
    assert jobs["shifts"].info["parameters"] == jobs["triton"].info["parameters"]
    # Two balanced Williams squares. Each arm appears twice in each slot.
    orders = [tuple(ARMS[(j+k) % 4] for j in (0, 1, 3, 2)) for k in (0, 1, 2, 3, 2, 0, 3, 1)]
    for i, order in enumerate(orders[:2] if cpu else orders):
        r["order"].append(order)
        for name in order:
            w = jobs[name].window(batches, 1+i if cpu else WARM+i*BLOCK, 1 if cpu else BLOCK)
            print(i, name, "targets/s", round(w["targets"]/w["seconds"]), "loss", round(w["loss"], 5), flush=True)
        save()
    r["complete"] = True
    save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size", choices="sml")
    p.add_argument("out", type=Path)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    run(args.size, args.out, args.cpu)
