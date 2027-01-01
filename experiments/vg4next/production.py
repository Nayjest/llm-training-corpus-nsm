"""Cross-check all three production releases in one process with zero LR."""
import gc
import json
from pathlib import Path
import statistics
import subprocess
import time
import tomllib
import unittest

import torch
from torch.nn import functional as F

from training import train, fused_text_ce
from training.test_text_decoder import TextDecoder

DEST = Path(__file__).parent / "release" / "paired.json"


def save(state):
    DEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = DEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, allow_nan=False, indent=2))
    tmp.replace(DEST)


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def errors(scores, labels):
    results = []
    for scale in (1., 5., 12.):
        x = (scores * scale).requires_grad_()
        ref = F.cross_entropy(x.float(), labels)
        grad, = torch.autograd.grad(ref, (x,))
        val = fused_text_ce.CompactCE.apply(x, labels)
        got, = torch.autograd.grad(val, (x,))
        diff = got.float() - grad.float()
        results.append(dict(scale=scale, loss_diff=float((val-ref).detach()), changed=int((grad != got).sum()),
                            max_abs=float(diff.abs().max()), rel=float(diff.norm()/grad.float().norm())))
        del x, grad, diff, got
    return results


def measure(size, version):
    cfg = tomllib.loads(Path(f'training/configs/{size}-c-e10.toml').read_text())
    cfg['model']['arch_version'] = version
    model = train.build(cfg,8192,0,0).cuda().train()
    opt = train.optimizer_of(model, dict(cfg["train"],lr=0.))
    decoder = train.text_decoder(model,35429)
    backend = train.training_geglu(model,version,"inductor",None)
    assert backend == "triton" and decoder is not model.model
    current = train.text_ce_backend(version,8192,backend,None)
    assert current == ("triton" if version=="4.1" else "torch")
    rows = torch.randint(1,8192,(32,512),generator=torch.Generator().manual_seed(7)).cuda()
    mask = torch.ones_like(rows,dtype=torch.bool)
    masked = mask.clone()
    masked[::3,:132] = False
    result = {}
    if version=="4.1":
        with torch.no_grad(), train.autocast(rows.device):
            hidden = model.model(input_ids=rows,use_cache=False).last_hidden_state
            logits = model.lm_head(hidden[:,:-1][masked[:,1:]])
        result["checks"] = errors(logits,rows[:,1:][masked[:,1:]])
        del logits,hidden
        print("agreement",size,result["checks"],flush=True)

    def loop(key,n):
        ce = "triton" if key=="4.1" else "torch"
        torch.cuda.reset_peak_memory_stats()
        start = clock()
        for _ in range(n):
            loss, count = train.text_loss(model,decoder,rows,32,0,mask,ce_backend=ce)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["train"]["clip"])
            opt.step()
            opt.zero_grad(set_to_none=True)
        elapsed = clock()-start
        assert int(count)==32*511 and torch.isfinite(loss)
        return dict(seconds=elapsed,peak_bytes=torch.cuda.max_memory_allocated(),loss=float(loss.detach()),
                    targets_s=32*511*n/elapsed)

    paths = ["4", "4.1"] if version=="4.1" else ["3.1"]
    for key in paths:
        loop(key,24)
    timings={p:[] for p in paths}
    for i in range(6):
        for key in (paths if i%2==0 else paths[::-1]):
            timings[key].append(loop(key,24))
    medians={k:statistics.median(r['targets_s'] for r in timings[k]) for k in paths}
    print(size,medians,flush=True)
    info=subprocess.check_output(['nvidia-smi','--query-gpu=power.limit,clocks.sm,temperature.gpu',
                                  '--format=csv,noheader'],text=True).strip()
    result.update(timings=timings,medians=medians,telemetry=info)
    return result


if __name__=="__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(7)
    res=unittest.TextTestRunner(verbosity=2).run(TextDecoder('test_compact_ce_gradient'))
    state=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda_test=res.wasSuccessful() and not res.skipped,
               sizes={})
    save(state)
    for size in "sml":
        state['sizes'][size]={}
        for v in ("4.1","3.1"):
            print("checking",size,v,flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            torch.compiler.reset()
            state['sizes'][size][v]=measure(size,v)
            save(state)
