"""Reproduce the exact seed-zero screen input on CPU, once for all timing jobs."""
from pathlib import Path
import numpy as np
from experiments.arch028.run import BPE, common, data, digest, read, recipe, tokenizer

HERE = Path(__file__).parent
OUTPUT = Path("training/checkpoints/qkv-input.npy")
STEPS = 484
EPOCH = "415c75a5e7dd9588f6135565e47ba9bd4775bde48afa27d9ade01d52747a69b2"


def prepare():
    cfg = recipe("s")
    cfg["train"]["epochs"] = 1
    ds = common.dataset(cfg["data"]["languages"])
    name = tokenizer.for_config(cfg, ds["version"])
    assert ds["version"] == "0.28.0" and common.sha256(common.TOKENIZERS/name/"tokenizer.json") == BPE
    tok = tokenizer.load(name)
    rows, _, schedule, _ = read(cfg, tok, 0, False)
    eos = data.eos_id(tok)
    ids, _ = schedule.packed(rows, 512, eos, 0, 0, tok, cfg["data"]["layouts"])
    assert digest(ids) == EPOCH
    x = ids[:STEPS*32].numpy()
    assert x.min() >= -1 and x.max() < 8192
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT, x.astype("int16"), allow_pickle=False)
    print("0.28.0", EPOCH, eos, x.shape, common.sha256(OUTPUT))


if __name__ == "__main__":
    prepare()
