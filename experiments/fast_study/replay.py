"""Replay the released recipe on CPU. No model or optimizer is created."""

from hashlib import sha256
from unittest.mock import patch

from experiments.fast_study.analyze import RESULTS, chat_trace, require
from experiments.fast_study.run import BPE, recipe
from training import common, data, tokenizer, train


def digest(tensor):
    return sha256(tensor.contiguous().numpy()).hexdigest()


def replay_chat(recs, tok, eos, cfg, seed, d, logs):
    """Stop the real chat phase at its call to the packer and audit just the consumed rows."""
    t = cfg["train"]
    steps = round(d["steps"] * cfg["chat"]["share"])
    context = cfg["model"]["context"]
    batch = t["batch"]
    captured = {}
    pack = data.packed

    class Captured(Exception):
        pass

    def capture(*args, **kwargs):
        ids, fill, masks = pack(*args, **kwargs)
        ids, masks = ids[:steps * batch], masks[:steps * batch]
        targets = ((ids[:, 1:] >= 0) & (masks[:, 1:] != 0)).sum(dim=1).cumsum(dim=0)
        for step, tokens, lr, logged_fill in logs:
            pos = (step - d["steps"]) * batch - 1
            require(int(targets[pos]) == tokens and logged_fill == round(fill, 4), f"chat seed {seed} step {step}")
        captured.update(ids_sha256=digest(ids), mask_sha256=digest(masks), steps=steps,
                        targets=int(targets[-1]), matched_log_rows=len(logs))
        raise Captured

    with patch.object(data, "packed", capture):
        try:
            train.chat_phase(None, None, recs, tok, eos, context, seed + 7919, steps, t,
                             lambda _: t["lr"] * .1, None, d["steps"], 10, 0)
        except Captured:
            return captured
    raise RuntimeError("The chat phase did not invoke the packer")


def replay():
    cfg = recipe("s")
    context = cfg["model"]["context"]
    spec = cfg["data"]
    dataset = common.dataset(spec["languages"])
    require(dataset["version"] == "0.23.0", "release")
    name = tokenizer.for_config(cfg, dataset["version"])
    require(common.sha256(common.TOKENIZERS / name / "tokenizer.json") == BPE, "tokenizer")
    tok = tokenizer.load(name)
    eos = data.eos_id(tok)
    records = [r for lang in spec["languages"] for r in data.encode(tok, lang, "train", data.types(lang))]
    recs = data.mixed(data.fitting(records, context), spec.get("weights", {}))
    output = {"version": dataset["version"], "tokenizer": BPE, "records": len(recs), "seeds": {}}
    for seed in range(3):
        path = RESULTS / f"s{seed}"
        d = common.read_json(path / "metrics.json")
        require(d["complete"] and d["data"] == dataset and d["train_records"] == len(recs), path)
        logs = chat_trace(path, d, "q")
        chat = replay_chat(recs, tok, eos, cfg, seed, d, logs)
        hashes = []
        print("replayed chat", seed, chat, flush=True)
        for epoch, part in enumerate(d["packed"]):
            ids, _ = data.packed(recs, context, eos, seed, epoch, tok, spec["layouts"])
            hashes.append(digest(ids))
            require(hashes[-1] == part["sha256"], f"seed {seed} epoch {epoch + 1}")
            del ids
        output["seeds"][str(seed)] = dict(chat=chat, text_sha256=hashes)
        print("replayed text", seed, len(hashes), flush=True)
    return output


if __name__ == "__main__":
    common.write_json(RESULTS / "replay.json", replay())
