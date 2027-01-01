"""Add residual Canon-A filters in every block of the winning vg4 trial."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from experiments.vg4lab import canon, delta, run
from experiments.vg4next import causal

HERE = Path(__file__).parent
CONTROL = HERE.parent / "vg4lab" / "results"
INPUTS = "2f5052007fb566ce9601881e4d7024773cb380d01122d06e17ea74d76e75ec76"
TOKENIZER = "3a62ac3920c8a58e1e55c893db23d3600af03122fb40ea0e8528c96917c7bebc"


def adapt(net):
    # The recurrent layer has no K/V history of its own. For cached
    # decoding, read the length from the first ordinary attention layer.
    delta.local_mix = causal.local_mix
    delta.adapt(net)
    return canon.adapt(net, hybrid=True)


def candidate(cfg, vocab, eos, seed, arm):
    assert arm == "combo"
    net = run.train.build(cfg, vocab, eos, seed)
    n = run.train.sizes(net)["total"]
    adapt(net)
    assert .999 * n <= run.train.sizes(net)["total"] <= n
    return net


def check(meta):
    assert meta["dataset"] == "0.36.0" and meta["seed"] == 0
    assert meta["inputs_sha"] == INPUTS and meta["tokenizer"]["tokenizer_sha256"] == TOKENIZER
    assert len(meta["counts"]) == 10 and sum(meta["counts"]) == 35429 and meta["chat_steps"] == 1771
    assert meta["chat_lr"] == .0001


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    size, = sys.argv[1:]
    assert size in ("s", "m", "l")
    meta = json.loads((run.DEST / "meta.json").read_text())
    check(meta)
    run.cases()
    print("Combined model with corrected recurrent cache", size, flush=True)
    evaluate = run.evaluate

    def checked(net, tok, eos, out, info):
        assert delta.local_mix is causal.local_mix
        assert all(hasattr(b, 'taps') for b in net.model.layers)
        # Keep the actual trained weights so the benchmark can be repeated.
        torch.save(net.state_dict(), out / "combo.pt")
        run.dump(out / 'cache_fix.json', dict(recurrent_history=True, before_generation=True))
        print("Saved final weights and checked the recurrent history before generation", flush=True)
        evaluate(net, tok, eos, out, info)

    with patch.object(run, "candidate", candidate), patch.object(run, "evaluate", checked):
        run.execute(meta, HERE / "results" / size, size, "combo")
