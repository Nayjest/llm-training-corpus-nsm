"""Rotate the four training paths on one GPU with a fixed dense batch."""
import gc
import json
from pathlib import Path
import statistics
import subprocess
import time
import tomllib
import unittest

import torch

from experiments.vg7lab.run import ARMS, candidate, train
from training.test_text_decoder import TextDecoder

DEST = Path(__file__).parent / "speed" / "gpu.json"


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def prepare(size, arm, rows):
    cfg = tomllib.loads(Path(f'training/configs/{size}-c-e10.toml').read_text())
    version = "6.1"
    model = candidate(cfg, 8192, 0, 0, arm).cuda().train()
    # Exercise nonzero learned coefficients, including the recurrent layer.
    gen = torch.Generator(device="cuda").manual_seed(5)
    for layer in model.model.layers:
        if layer.taps is not None:
            layer.taps.detach().normal_(std=.1, generator=gen)
        if layer.ffn_taps is not None:
            layer.ffn_taps.detach().normal_(std=.1, generator=gen)
    opt = train.optimizer_of(model, dict(cfg["train"], lr=0.))
    decoder = train.text_decoder(model, 35429)
    backend = train.training_geglu(model, version, "inductor", None)
    assert backend == "triton" and decoder is not model.model
    ce = train.text_ce_backend(version, 8192, backend, None)
    assert ce == "triton"
    canon = train.training_canon(model, version, "inductor", backend, None)
    assert canon == "triton"
    delta = train.training_delta(model, version, "inductor", backend, None)
    assert delta == "triton"
    assert sum(x.training_delta is not None for x in model.model.layers) == len(model.config.delta_slots)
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


def measure(size):
    rows = torch.randint(1, 8192, (32, 512), generator=torch.Generator().manual_seed(7)).cuda()
    paths = {}
    for arm in ARMS:
        print("warmup", size, arm, flush=True)
        paths[arm] = prepare(size, arm, rows)
        paths[arm](24)
    timings = {k: [] for k in paths}
    labels = list(paths)
    for i in range(len(labels)):
        for label in labels[i:] + labels[:i]:
            timings[label].append(paths[label](24))
    medians = {v: statistics.median(r['targets_s'] for r in timings[v]) for v in labels}
    print(size, medians, flush=True)
    info = subprocess.check_output(['nvidia-smi', '--query-gpu=power.limit,clocks.sm,temperature.gpu',
                                    '--format=csv,noheader'], text=True).strip()
    return dict(timings=timings, medians=medians, telemetry=info)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(7)
    result = unittest.TextTestRunner(verbosity=2).run(TextDecoder("test_cuda_delta_gradients"))
    state = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                 cuda_test=result.wasSuccessful() and not result.skipped, sizes={})
    DEST.parent.mkdir(parents=True, exist_ok=True)
    assert state["cuda_test"]
    for size in ("s", "m", "l"):
        gc.collect()
        torch.cuda.empty_cache()
        torch.compiler.reset()
        state['sizes'][size] = measure(size)
        tmp = DEST.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, allow_nan=False, indent=2))
        tmp.replace(DEST)
