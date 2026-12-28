"""Match two 96-step refinements starting from one freshly trained prefix."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from training import common, data, tokenizer, train
from training.model import export
from . import screen
from .intelligence import run as probe


def run(size, seed, out, cpu):
    cfg = screen.recipe(size)
    device = torch.device("cpu" if cpu else "cuda")
    steps = 4 if cpu else screen.STEPS
    if cpu:
        cfg["train"].update(warmup=2, batch=2)
    torch.backends.cuda.matmul.allow_tf32 = True
    ds = common.dataset(cfg["data"]["languages"])
    if ds["version"] != "0.25.0":
        raise ValueError("unexpected dataset")
    name = tokenizer.for_config(cfg, ds["version"])
    if common.sha256(common.TOKENIZERS / name / "tokenizer.json") != screen.BPE:
        raise ValueError("unexpected tokenizer")
    tok = tokenizer.load(name)
    eos = data.eos_id(tok)
    print("packing", size, seed, flush=True)
    tensor, _, _ = screen.inputs(cfg, tok, seed, steps, cpu)
    batches = tensor.long().to(device).split(cfg["train"]["batch"])
    net, opt = screen.candidate(cfg, screen.REFERENCE, tok.get_vocab_size(), eos, seed, device)
    loss, tokens = screen.window(net, opt, batches, 0, cfg["train"], eos)
    print("prefix complete", steps, loss, tokens, flush=True)
    del opt, batches
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        export(net, path)
        train.hf_tokenizer(tok, chat=True).save_pretrained(path)
        del net
        args = probe.parse_args(["--export", tmp, "--device", device.type, "--seed", str(seed),
                                 "--panel-limit", "0", "--eval-batch", "4" if cpu else "32",
                                 *(["--smoke"] if cpu else [])])
        report = probe.run(args)
    del report["export"]
    report["prefix"] = dict(size=size, steps=steps, tokens=tokens, seed=seed, loss=loss,
                            source=common.git()["commit"], data=ds, tokenizer=screen.BPE,
                            packed=hashlib.sha256(tensor.numpy()).hexdigest())
    out.mkdir(exist_ok=True, parents=True)
    common.write_json(out / "refine.json", report)
    print("finished", size, seed, report["comparisons"]["contrast_vs_control"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=("4xs", "s", "m", "l"))
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("out", type=Path)
    parser.add_argument("--cpu", action="store_true")
    run(**vars(parser.parse_args()))
