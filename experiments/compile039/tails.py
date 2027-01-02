"""One-off short slices within partial book batches. Isolate the pass whose dispatch changes."""
import json
from pathlib import Path
import time
import tomllib

import torch
from torch._dynamo.utils import counters
from training import train


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def measure(size):
    torch.compiler.reset()
    counters.clear()
    cfg = tomllib.loads(Path(f"training/configs/{size}-c-e10.toml").read_text())
    net = train.build(cfg, 8192, 0, 0).cuda().train()
    gen = torch.Generator(device="cuda").manual_seed(7)
    for layer in net.model.layers:
        if layer.taps is not None:
            layer.taps.detach().normal_(std=.1, generator=gen)
    net.model.binding.out.weight.detach().normal_(std=.02, generator=gen)
    dec = train.text_decoder(net, 39942)
    backend = train.training_geglu(net, 8, "inductor", None)
    ce = train.text_ce_backend(8, 8192, backend, None)
    canon = train.training_canon(net, 8, "inductor", backend, None)
    delta = train.training_delta(net, 8, "inductor", backend, None, context=512)
    assert backend == ce == canon == delta == "triton" and dec is not net.model
    source = torch.load("training/checkpoints/compile039.pt", weights_only=True, map_location="cpu")
    ids, mask, long = source
    result = dict(size=size, torch=torch.__version__, gpu=torch.cuda.get_device_name(), probes=[])
    path = Path(__file__).parent / "tails" / (size+".json")
    path.parent.mkdir(parents=True, exist_ok=True)

    def run(batch_size):
        net.zero_grad(set_to_none=True)
        start = clock()
        loss, n = train.text_loss(net, dec, x, batch_size, 0, m, ce_backend=ce)
        loss.backward()
        elapsed = clock() - start
        return dict(seconds=elapsed, loss=float(loss.detach()), targets=int(n),
                    graphs=counters["stats"]["unique_graphs"]), torch.cat(
                    [p.grad.flatten() for p in net.parameters() if p.grad is not None])

    for i, count in [(1,20), (2,8), (1,12), (0,16)]:
        x = ids[i, ~long[i]][:count].long().cuda()
        m = mask[i, ~long[i]][:count].cuda()
        assert x.shape == m.shape == (count,512)
        if count == 20:
            result["warmup"], _ = run(count)
            print(size, "warmup", result["warmup"], flush=True)
            continue
        eager, v = run(32)
        compiled, ref = run(count)
        assert eager["targets"] == compiled["targets"] and compiled["graphs"] == eager["graphs"] + 1
        row = dict(rows=count, eager=eager, compiled=compiled, relative_l2=float((v-ref).norm()/ref.norm()))
        result["probes"].append(row)
        print(size, row, flush=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        tmp.replace(path)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    for name in ("recompile_limit", "cache_size_limit"):
        if hasattr(torch._dynamo.config, name):
            setattr(torch._dynamo.config, name, 32)
    for size in "lms":
        measure(size)
