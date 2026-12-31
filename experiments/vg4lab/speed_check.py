"""Warm training throughput in one process on one GPU. No parameter updates."""
import gc
import json
from pathlib import Path
from statistics import median
import subprocess
import tomllib

import torch

from experiments.vg4lab.run import candidate, dump, now
from training import train


def measure(cfg, arm, batch, mask):
    net = candidate(cfg, 8192, 0, 0, arm).cuda().train()
    t = cfg['train']
    opt = train.optimizer_of(net, dict(t, lr=0.))
    decoder = train.text_decoder(net, 35429)
    assert decoder is not net.model
    assert train.training_geglu(net, '3.1', 'inductor', None) == 'triton'
    torch.cuda.reset_peak_memory_stats()

    def loop(n):
        start = now()
        for _ in range(n):
            loss, count = train.text_loss(net, decoder, batch, len(batch), 0, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), t["clip"])
            opt.step()
            opt.zero_grad(set_to_none=True)
        elapsed = now() - start
        assert torch.isfinite(loss) and int(count) == 32 * 511
        return elapsed
    cold = loop(32)
    seconds = [loop(32) for i in range(3)]
    result = dict(arm=arm, steps=32, warmup_s=cold, seconds=seconds,
                  tokens_s=32 * 32 * 511 / median(seconds),
                  peak_bytes=torch.cuda.max_memory_allocated())
    try:
        result['telemetry'] = subprocess.check_output([
            'nvidia-smi', '--query-gpu=power.limit,clocks.sm,temperature.gpu',
            '--format=csv,noheader'], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return result


if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = True
    folder = Path("experiments/vg4lab/speed")
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / 'gpu.json'
    stats = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, sizes={})
    batch = torch.randint(1, 8192, (32, 512), generator=torch.Generator().manual_seed(7)).cuda()
    mask = torch.ones_like(batch, dtype=torch.bool)
    for size, order in zip("sml", (("delta","canon","attnres","ffn"), ("ffn","attnres","canon","delta"),
                                    ("canon","delta","ffn","attnres"))):
        cfg = tomllib.loads(Path(f'training/configs/{size}-c-e10.toml').read_text())
        stats["sizes"][size] = []
        for arm in ("base", *order, "base"):
            print("timing", size, arm, flush=True)
            row = measure(cfg, arm, batch, mask)
            stats["sizes"][size].append(row)
            dump(file, stats)
            print(size, arm, round(row["tokens_s"]), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            torch.compiler.reset()

