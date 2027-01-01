"""Confirm the actual vg6 dispatch and warmed throughput vs vg5 and vg5.1."""
import gc
import json
from pathlib import Path
import statistics
import subprocess
import time
import tomllib
import unittest

import torch

from training import train
from training.test_text_decoder import TextDecoder

DEST = Path(__file__).parent / "release" / "vg6.json"


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def prepare(size, version, rows):
    cfg = tomllib.loads(Path(f'training/configs/{size}-c-e10.toml').read_text())
    cfg['model']['arch_version'] = version
    model = train.build(cfg, 8192, 0, 0).cuda().train()
    # Exercise nonzero learned coefficients, including the recurrent layer.
    gen = torch.Generator(device="cuda").manual_seed(5)
    for layer in model.model.layers:
        if layer.taps is not None:
            layer.taps.detach().normal_(std=.1, generator=gen)
    opt = train.optimizer_of(model, dict(cfg["train"], lr=0.))
    decoder = train.text_decoder(model, 35429)
    backend = train.training_geglu(model, version, "inductor", None)
    assert backend == "triton" and decoder is not model.model
    ce = train.text_ce_backend(version, 8192, backend, None)
    assert ce == "triton"
    canon = train.training_canon(model, version, "inductor", backend, None)
    assert canon == ("torch" if version == 5 else "triton")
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
    for version in (5, "5.1", 6):
        print("warmup", size, version, flush=True)
        paths[str(version)] = prepare(size, version, rows)
        paths[str(version)](24)
    timings = {k: [] for k in paths}
    labels = list(paths)
    for i in range(6):
        order = labels[i//2:] + labels[:i//2]
        for label in (order if i%2 == 0 else order[::-1]):
            timings[label].append(paths[label](24))
    medians = {v: statistics.median(r['targets_s'] for r in timings[v]) for v in labels}
    print(size, medians, flush=True)
    info = subprocess.check_output(['nvidia-smi', '--query-gpu=power.limit,clocks.sm,temperature.gpu',
                                    '--format=csv,noheader'], text=True).strip()
    return dict(timings=timings, medians=medians, telemetry=info)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(7)
    result = unittest.TextTestRunner(verbosity=2).run(TextDecoder("test_cuda_canon_gradients"))
    state = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                 cuda_test=result.wasSuccessful() and not result.skipped, sizes={})
    DEST.parent.mkdir(parents=True, exist_ok=True)
    for size in "sml":
        gc.collect()
        torch.cuda.empty_cache()
        torch.compiler.reset()
        state['sizes'][size] = measure(size)
        tmp = DEST.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, allow_nan=False, indent=2))
        tmp.replace(DEST)
