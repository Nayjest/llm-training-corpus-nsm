"""Interleaved C-e10 training paths on a shared RTX 3090, without learning."""
import gc
import json
from pathlib import Path
import statistics
import subprocess
import time
import tomllib
import traceback

import torch

from training import train
from experiments.vg6lab import fused, run

DEST = Path(__file__).parent / "speed" / "gpu.json"


def save(state):
    DEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = DEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, allow_nan=False, indent=2))
    tmp.replace(DEST)


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def prepare(size, arm, rows):
    cfg = tomllib.loads(Path(f'training/configs/{size}-c-e10.toml').read_text())
    model = run.candidate(cfg, 8192, 0, 0, "vg5" if arm == "fused" else arm)
    if arm == "fused":
        fused.adapt(model)
    model.cuda().train()
    opt = train.optimizer_of(model, dict(cfg["train"], lr=0.))
    decoder = train.text_decoder(model, 35429)
    backend = train.training_geglu(model, 5, "inductor", None)
    assert backend == "triton" and decoder is not model.model
    ce = train.text_ce_backend(5, 8192, backend, None)
    assert ce == "triton"
    teacher = torch.ones_like(rows, dtype=torch.bool)

    def loop(n):
        start = clock()
        for _ in range(n):
            loss, count = train.text_loss(model, decoder, rows, 32, 0, teacher, ce_backend=ce)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["clip"])
            opt.step()
            opt.zero_grad(set_to_none=True)
        elapsed = clock() - start
        assert int(count) == 32*511 and torch.isfinite(loss)
        return dict(seconds=elapsed, loss=float(loss.detach()), targets_s=32*511*n/elapsed)
    return loop


def measure(size, state):
    rows = torch.randint(1, 8192, (32, 512), generator=torch.Generator().manual_seed(7)).cuda()
    paths = {}
    labels = ["vg5", "fused", "selective", "placement", "parallel"]
    for label in labels:
        if label == "fused" and "numeric_error" in state:
            continue
        print("warmup", size, label, flush=True)
        try:
            loop = prepare(size, label, rows)
            loop(20)
            paths[label] = loop
        except Exception as exc:
            print("error", size, label, type(exc).__name__, str(exc)[:120], flush=True)
            traceback.print_exc()
            state.setdefault('errors', {})[size + '-' + label] = type(exc).__name__
            save(state)
            gc.collect()
            torch.cuda.empty_cache()
    assert "vg5" in paths
    labels = list(paths)
    timings = {k: [] for k in paths}
    for i in range(len(labels)):
        order = labels[i:] + labels[:i]
        for label in order:
            timings[label].append(paths[label](24))
    medians = {v: statistics.median(r['targets_s'] for r in timings[v]) for v in labels}
    print(size, medians, flush=True)
    info = subprocess.check_output(['nvidia-smi', '--query-gpu=power.limit,clocks.sm,temperature.gpu',
                                    '--format=csv,noheader'], text=True).strip()
    return dict(timings=timings, medians=medians, telemetry=info)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(7)
    state = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, sizes={})
    try:
        state['checks'] = fused.gpu_check()
        print('numeric checks passed', flush=True)
    except Exception as exc:
        traceback.print_exc()
        state['numeric_error'] = type(exc).__name__
    save(state)
    for size in "sml":
        gc.collect()
        torch.cuda.empty_cache()
        torch.compiler.reset()
        state['sizes'][size] = measure(size, state)
        save(state)
