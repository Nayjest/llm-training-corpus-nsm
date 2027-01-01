"""Direct FP32 comparison on normalized inputs plus a warmed training microbenchmark."""
import json
from pathlib import Path
import statistics
import time
import torch

from training import value_gated
from training import fused_delta as tensor_delta
from experiments.vg6lab import ieee_delta as fused_delta

DEST = Path(__file__).parent / "deltatime"


def dump(rec):
    DEST.mkdir(parents=True, exist_ok=True)
    p = DEST / "probe.json"
    p.write_text(json.dumps(rec, indent=1, allow_nan=False))


def inputs(batch, heads, length, kind):
    shape = batch, heads, length, 64
    torch.manual_seed(29)
    q, k, e, z, log, grad = [torch.randn(shape, device="cuda") for _ in range(6)]
    q, k = [torch.nn.functional.normalize(t, dim=-1) for t in (q, k)]
    if kind == "repeated":
        k = k[:, :, :1].expand(shape).contiguous()
    e = e.sigmoid()*k
    log = -torch.nn.functional.softplus(log-4).clamp_max(.125)
    if kind == "limit":
        log.fill_(-.125)
    if kind == "no_decay":
        log.zero_()
    return tuple(x.requires_grad_() for x in (q,k,e,z,log)), grad


def original(q,k,e,z,log):
    return value_gated._delta_chunks(q,k,e,z,log,q.new_zeros((*q.shape[:2],64,64)))[0]


def run(f, args, grad):
    y = f(*args)
    return y, *torch.autograd.grad(y, args, grad)


def numeric(f, kind):
    args, grad = inputs(2, 5, 512, kind)
    ref = run(original, args, grad)
    got = run(f, args, grad)
    err = [float((a-b).detach().norm()/a.detach().norm()) for a,b in zip(ref,got)]
    assert all(0 <= n < 1. for n in err), err
    print(kind, max(err), flush=True)
    return err


def bench(f, args, grad):
    def one():
        run(f, args, grad)
    for _ in range(12):
        one()
    times = []
    torch.cuda.synchronize()
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(35):
            one()
        torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1000/35)
    return dict(times_ms=times, median_ms=statistics.median(times))


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    data = {"gpu":torch.cuda.get_device_name(), "torch":str(torch.__version__), "checks":{}, "timing":{}}
    for key, f in (("fp32",fused_delta.Fused.apply),("tf32x3",tensor_delta.Fused.apply)):
        print("checking",key,flush=True)
        data["checks"][key] = {case:numeric(f,case) for case in ("standard","limit","no_decay","repeated")}
        dump(data)
    data["passed"] = {key:max(max(errors) for errors in kinds.values()) < .0001 for key,kinds in data["checks"].items()}
    print("error below 1e-4", data["passed"], flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    args,grad = inputs(32,7,512,"standard")
    for key,f in (("fp32",fused_delta.Fused.apply),("tf32x3",tensor_delta.Fused.apply),("vg6",original)):
        print("compiling",key,flush=True)
        compiled = torch.compile(f,fullgraph=True,dynamic=False)
        data["timing"][key] = bench(compiled,args,grad)
        print(key,data["timing"][key],flush=True)
        dump(data)
