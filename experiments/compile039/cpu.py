"""Count Dynamo graphs and verify forward and backward without a GPU."""
from pathlib import Path
import json
import tomllib
import torch

from training import train
from experiments.compile039.shapes import variable_rows


def measure(model, flex):
    count = 0

    def trace(graph, _):
        nonlocal count
        count += 1
        return graph.forward

    torch.compiler.reset()
    wrapped = variable_rows(model, trace) if flex else torch.compile(
        model.model, backend=trace, fullgraph=True, dynamic=False)
    gen = torch.Generator().manual_seed(971)
    runs = []
    for books in (4, 3, 5, 4):
        for rows, length in ((32-books*4, 512), (books, 2048)):
            ids = torch.randint(0, 100, (rows, length), generator=gen)
            model.zero_grad(set_to_none=True)
            out = wrapped(input_ids=ids, use_cache=False).last_hidden_state
            out.square().mean().backward()
            runs.append((out.detach(), [p.grad.detach() for p in model.parameters() if p.grad is not None]))
            print(flex, rows, length, count, flush=True)
    return count, runs


if __name__ == "__main__":
    cfg = tomllib.loads(Path("training/configs/4xs.toml").read_text())
    # Use the same short and long widths as the release, at reduced model width.
    cfg["books"] = {"context": 2048}
    model = train.build(cfg, 8192, 0, 0).train()
    static, a = measure(model, False)
    variable, b = measure(model, True)
    assert static == 6 and variable == 2, (static, variable)
    for (out1, g1), (out2, g2) in zip(a, b, strict=True):
        torch.testing.assert_close(out1, out2, rtol=0, atol=0)
        for x, y in zip(g1, g2, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
    print("All hidden states and gradients equal")
    Path(__file__).with_name("cpu.json").write_text(json.dumps(dict(static=static, variable=variable,
                  exact=True, calls=len(a)), indent=2)+"\n")
