"""Confirm the compiled vg6.1 text steps against the vg6 reference."""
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

DEST = Path(__file__).parent / "deltatime" / "steps.json"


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
    assert canon == ("torch" if size == "2xl" else "triton")
    delta = train.training_delta(model, version, "inductor", backend, None)
    if version == "6.1":
        assert delta == "triton"
        assert sum(x.training_delta is not None for x in model.model.layers) == 2
    else:
        assert delta == "torch"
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
    loss, count = train.text_loss(model, decoder, rows, 32, 0, teacher, ce_backend=ce)
    loss.backward()
    assert int(count) == 16352
    grad = torch.cat([p.grad.detach().flatten() for p in model.parameters()]).cpu()
    opt.zero_grad(set_to_none=True)
    return loop, grad, float(loss.detach())


def measure(size):
    rows = torch.randint(1, 8192, (32, 512), generator=torch.Generator().manual_seed(7)).cuda()
    paths = {}
    for version in (6, "6.1"):
        print("warmup", size, version, flush=True)
        paths[str(version)], grad, loss = prepare(size, version, rows)
        if version == 6:
            reference, value = grad, loss
        else:
            error = float((reference-grad).norm()/reference.norm())
            change = abs(loss-value)
            print("difference", size, error, change, flush=True)
            assert error < .03 and change < .01
            del reference, grad
        paths[str(version)](24)
    timings = {k: [] for k in paths}
    labels = list(paths)
    for i in range(6):
        order = labels
        for label in (order if i%2 == 0 else order[::-1]):
            timings[label].append(paths[label](24))
    medians = {v: statistics.median(r['targets_s'] for r in timings[v]) for v in labels}
    print(size, medians, flush=True)
    info = subprocess.check_output(['nvidia-smi', '--query-gpu=power.limit,clocks.sm,temperature.gpu',
                                    '--format=csv,noheader'], text=True).strip()
    return dict(timings=timings, medians=medians, telemetry=info, grad_rel=error, loss_abs=change)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(7)
    result = unittest.TextTestRunner(verbosity=2).run(TextDecoder("test_cuda_delta_gradients"))
    state = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                 cuda_test=result.wasSuccessful() and not result.skipped, sizes={})
    DEST.parent.mkdir(parents=True, exist_ok=True)
    assert state["cuda_test"]
    for size in ("s", "m", "l", "2xl"):
        gc.collect()
        torch.cuda.empty_cache()
        torch.compiler.reset()
        state['sizes'][size] = measure(size)
        tmp = DEST.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, allow_nan=False, indent=2))
        tmp.replace(DEST)
