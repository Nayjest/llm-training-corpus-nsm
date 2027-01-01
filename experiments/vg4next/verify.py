"""One GPU check of the actual vg4.1 trainer, run against the candidate code."""
import gc
import json
from pathlib import Path
import statistics
import subprocess
import time
import tomllib
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from training import train, fused_text_ce
from training.test_text_decoder import TextDecoder
from experiments.vg4next.row_ce import Both


HERE = Path(__file__).parent
DEST = HERE / 'verified' / 'training.json'


def save(state):
    DEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = DEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, allow_nan=False, indent=2))
    tmp.replace(DEST)


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def errors(x, labels):
    def result(fn):
        val = fn(x, labels)
        grad, = torch.autograd.grad(val,(x,))
        return val.detach(), grad
    ref, grad = result(lambda h,t: F.cross_entropy(h.float(),t))
    checks = {}
    for key, op in (("compact",fused_text_ce.CompactCE), ("both",Both)):
        actual, got = result(op.apply)
        err = got.float()-grad.float()
        checks[key] = dict(loss_diff=float(actual-ref),changed=int((grad != got).sum()),
                           max_abs=float(err.abs().max()),relative=float(err.norm()/grad.float().norm()))
    return dict(shape=list(x.shape),reference_loss=float(ref),checks=checks)


def measure(size):
    cfg = tomllib.loads(Path(f'training/configs/{size}-c-e10.toml').read_text())
    model = train.build(cfg,8192,0,0).cuda().train()
    opt = train.optimizer_of(model, dict(cfg["train"],lr=0.))
    decoder = train.text_decoder(model,35429)
    assert decoder is not model.model
    backend = train.training_geglu(model,"4.1","inductor",None)
    assert train.text_ce_backend("4.1",8192,backend,None) == "triton"
    assert train.text_ce_backend(4,8192,backend,None) == "torch"
    rows = torch.randint(1,8192,(32,512),generator=torch.Generator().manual_seed(7)).cuda()
    mask = torch.ones_like(rows,dtype=torch.bool)
    masked = mask.clone()
    masked[::3,:132] = False
    # Compare both gradients with PyTorch on the *same* model output tensor.
    with torch.no_grad(), train.autocast(rows.device):
        hidden = model.model(input_ids=rows,use_cache=False).last_hidden_state
        logits = model.lm_head(hidden[:,:-1][masked[:,1:]])
    checks = errors(logits.detach().requires_grad_(),rows[:,1:][masked[:,1:]])
    print('logit checks',size,checks,flush=True)
    del logits,hidden

    def loop(op,n):
        backend = "torch" if op=="native" else "triton"
        fn = Both if op=="both" else fused_text_ce.CompactCE
        with patch.object(fused_text_ce, "CompactCE", fn):
            torch.cuda.reset_peak_memory_stats()
            begin = clock()
            for _ in range(n):
                loss, count = train.text_loss(model,decoder,rows,32,0,mask,ce_backend=backend)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["train"]["clip"])
                opt.step()
                opt.zero_grad(set_to_none=True)
            seconds = clock()-begin
            assert int(count)==32*511 and torch.isfinite(loss)
            return dict(seconds=seconds, peak_bytes=torch.cuda.max_memory_allocated(),
                        loss=float(loss.detach()),targets_s=32*511*n/seconds)

    paths = ["native","compact","both"]
    for path in paths:
        loop(path,24)
    timings={p:[] for p in paths}
    for i in range(6):
        order=paths[i%3:]+paths[:i%3]
        if i>=3:
            order=order[::-1]
        for path in order:
            timings[path].append(loop(path,24))
    medians={p:statistics.median(r['targets_s'] for r in timings[p]) for p in paths}
    print(size,medians,flush=True)
    info=subprocess.check_output(['nvidia-smi','--query-gpu=power.limit,clocks.sm,temperature.gpu',
                                  '--format=csv,noheader'],text=True).strip()
    return dict(timings=timings,medians=medians,checks=checks,telemetry=info)


if __name__=="__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(7)
    suite=unittest.TestSuite([TextDecoder('test_compact_ce_gradient')])
    res=unittest.TextTestRunner(verbosity=2).run(suite)
    state=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda_test=res.wasSuccessful() and not res.skipped,
               sizes={})
    save(state)
    for size in "sml":
        print("checking",size,flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.compiler.reset()
        state['sizes'][size]=measure(size)
        save(state)
    suite=unittest.TestSuite([TextDecoder('test_cuda_geglu_updates')])
    res=unittest.TextTestRunner(verbosity=2).run(suite)
    state['geglu_test']=res.wasSuccessful() and not res.skipped
    save(state)
