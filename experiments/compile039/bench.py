"""One CUDA process and one compilation policy per invocation."""
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import time
import tomllib

import torch
from torch._dynamo.utils import counters
from experiments.compile039.shapes import variable_rows
from training import train


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def run(size, policy, phase, tmp):
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    for name in ("recompile_limit", "cache_size_limit"):
        if hasattr(torch._dynamo.config, name):
            setattr(torch._dynamo.config, name, 32)
    cfg = tomllib.loads(Path(f'training/configs/{size}-c-e10.toml').read_text())
    t = cfg["train"]
    net = train.build(cfg, 8192, 0, 0).cuda().train()
    gen = torch.Generator(device="cuda").manual_seed(7)
    for layer in net.model.layers:
        if layer.taps is not None:
            layer.taps.detach().normal_(std=.1, generator=gen)
    net.model.binding.out.weight.detach().normal_(std=.02, generator=gen)
    opt = train.optimizer_of(net, dict(t, lr=0.))
    source = torch.load("training/checkpoints/compile039.pt", weights_only=True, map_location="cpu")
    digest = hashlib.sha256()
    for x in source:
        digest.update(x.numpy().tobytes())
    ids, mask, long = [x.cuda() for x in source]
    ids = ids.long()
    started = clock()
    dec = train.text_decoder(net, 6761) if policy == "static" else variable_rows(net)
    backend = train.training_geglu(net, 8, "inductor", None)
    ce = train.text_ce_backend(8, 8192, backend, None)
    canon = train.training_canon(net, 8, "inductor", backend, None)
    delta = train.training_delta(net, 8, "inductor", backend, None, context=512)
    assert backend == ce == canon == delta == "triton" and dec is not net.model
    dst = Path(__file__).parent / "results" / size / f"{policy}-{phase}.json"
    probes, blocks = [], []
    info = dict(size=size, policy=policy, phase=phase, gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, inputs=digest.hexdigest(), setup_s=started-t0,
                decoder_s=clock()-started, probes=probes, block_s=blocks, batches=len(ids))

    def save():
        info["graphs"] = counters["stats"]["unique_graphs"]
        info["fx"] = {k: v for k,v in counters["inductor"].items() if k.startswith("fxgraph_cache")}
        info["peak_mib"] = round(torch.cuda.max_memory_allocated()/2**20, 1)
        out = dst.with_suffix(".tmp")
        out.write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
        out.replace(dst)

    def step(i):
        opt.zero_grad(set_to_none=True)
        loss, n = train.text_step(net, dec, ids[i], t, 0, mask[i], ce_backend=ce,
                                  long_rows=long[i], span=4)
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), t["clip"])
        opt.step()
        return loss.detach(), n, norm

    for i in range(3):
        start = clock()
        loss, n, norm = step(i)
        seconds = clock() - start
        # The optimizer has zero LR. Compare clipped gradients after stopping the clock.
        vec = torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None]).cpu()
        ref = tmp / f"static-{i}.pt"
        probe = dict(seconds=seconds, loss=float(loss), targets=int(n), grad_norm=float(norm),
                     books=int(long[i].sum())//4)
        if policy == "static" and phase == "cold":
            torch.save(vec, ref)
        else:
            orig = torch.load(ref, weights_only=True, map_location="cpu")
            probe.update(relative_l2=float((vec-orig).norm()/orig.norm()),
                         max_abs=float((vec-orig).abs().max()))
            del orig
        del vec
        probes.append(probe)
        save()
        print(size, policy, phase, i, round(seconds, 3), info["graphs"], probe.get("relative_l2"), flush=True)
    for _ in range(4):
        start = clock()
        for i in range(len(ids)):
            loss, n, norm = step(i)
        blocks.append(clock()-start)
        assert torch.isfinite(loss) and torch.isfinite(norm)
    info["median_ms"] = median(blocks)*1000/len(ids)
    info["telemetry"] = subprocess.check_output(["nvidia-smi",
        "--query-gpu=power.limit,clocks.sm,temperature.gpu","--format=csv,noheader"], text=True).strip()
    save()
    print(size, policy, phase, "ms/step", round(info["median_ms"], 3), info["fx"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:4], Path(sys.argv[4]))
