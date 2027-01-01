"""Interleave the vg4, vg4.1 and vg5 release paths on a single card at zero LR."""
import gc
import json
from pathlib import Path
import statistics
import subprocess
import tomllib
import unittest

import torch

from training import train
from training.test_text_decoder import TextDecoder
from experiments.vg4next.production import clock, errors

DEST = Path(__file__).parent / "vg5" / "training.json"


def prepare(size, version, rows, teacher):
    cfg = tomllib.loads(Path(f'training/configs/{size}-c-e10.toml').read_text())
    cfg['model']['arch_version'] = version
    model = train.build(cfg, 8192, 0, 0).cuda().train()
    assert model.config.canon == (version == 5)
    opt = train.optimizer_of(model, dict(cfg["train"], lr=0.))
    decoder = train.text_decoder(model, 35429)
    backend = train.training_geglu(model, version, "inductor", None)
    assert backend == "triton" and decoder is not model.model
    assert train.text_ce_backend(version, 8192, backend, None) == "triton"
    checks = []
    if version == 5:
        with torch.no_grad(), train.autocast(rows.device):
            hidden = model.model(input_ids=rows, use_cache=False).last_hidden_state
            mask = teacher.clone()
            mask[::3, :132] = False
            logits = model.lm_head(hidden[:, :-1][mask[:, 1:]])
        checks = errors(logits, rows[:, 1:][mask[:, 1:]])
        del logits, hidden
        print("agreement", size, checks, flush=True)

    def loop(ce, n):
        torch.cuda.reset_peak_memory_stats()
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
    return loop, checks


def measure(size):
    rows = torch.randint(1, 8192, (32, 512), generator=torch.Generator().manual_seed(7)).cuda()
    teacher = torch.ones_like(rows, dtype=torch.bool)
    old, _ = prepare(size, "4.1", rows, teacher)
    new, checks = prepare(size, 5, rows, teacher)
    paths = {"4": (old, "torch"), "4.1": (old, "triton"), "5": (new, "triton")}
    for label, (call, backend) in paths.items():
        print("warmup", size, label, flush=True)
        call(backend, 24)
    timings = {k: [] for k in paths}
    labels = list(paths)
    for i in range(6):
        order = labels[i%3:] + labels[:i%3]
        for label in (order if i < 3 else order[::-1]):
            call, backend = paths[label]
            timings[label].append(call(backend, 24))
    medians = {v: statistics.median(r['targets_s'] for r in timings[v]) for v in labels}
    print(size, medians, flush=True)
    info = subprocess.check_output(['nvidia-smi', '--query-gpu=power.limit,clocks.sm,temperature.gpu',
                                    '--format=csv,noheader'], text=True).strip()
    return dict(checks=checks, timings=timings, medians=medians, telemetry=info)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(7)
    result = unittest.TextTestRunner(verbosity=2).run(TextDecoder('test_compact_ce_gradient'))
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
