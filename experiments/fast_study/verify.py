"""Check the retained Packed seed-0 exports in Transformers on CPU."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import Qwen3ForCausalLM

from experiments.fast_study.analyze import PARAMETERS, RESULTS, cases, require
from experiments.fast_study.run import ROOT
from training import common
from training.packed import pack, unpack


@torch.inference_mode()
def verify(size):
    folder = RESULTS / (size + "0")
    metrics = common.read_json(folder / "metrics.json")
    path = folder / "final"
    sha = common.sha256(path / "model.safetensors")
    require(metrics["complete"] and metrics["export_sha256"] == sha, path)
    native, info = Qwen3ForCausalLM.from_pretrained(path, local_files_only=True, output_loading_info=True)
    require(not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")), path)
    require(native.config.model_type == "qwen3" and native.model.embed_tokens.weight is native.lm_head.weight, path)
    require(sum(p.numel() for p in native.parameters()) == PARAMETERS[size], path)
    native.eval()
    packed = pack(native)
    back = unpack(packed)
    torch.testing.assert_close(native.state_dict(), back.state_dict(), rtol=0, atol=0)
    del back
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    prompts = common.read_json(ROOT / "prompts.json")
    require(len(prompts) == len(cases()), path)
    eos = native.config.eos_token_id
    seqs = sorted(([eos] + tok.encode(p, add_special_tokens=False).ids for p in prompts), key=len)
    matched, max_diff = 0, 0.
    for i in range(0, len(seqs), 24):
        batch = seqs[i:i+24]
        width = max(map(len, batch))
        ids = torch.full((len(batch), width), eos, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, seq in enumerate(batch):
            ids[j, -len(seq):] = torch.tensor(seq)
            mask[j, -len(seq):] = 1
        kwargs = dict(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=1,
                      position_ids=(mask.cumsum(dim=1) - 1).clamp_min(0))
        logits = native(**kwargs).logits
        candidate = packed(**kwargs).logits
        matched += int((logits.argmax(-1) == candidate.argmax(-1)).sum())
        max_diff = max(max_diff, float((logits - candidate).abs().max()))
        torch.testing.assert_close(logits, candidate, rtol=2e-4, atol=2e-4)
    return dict(size=size, export_sha256=sha, first_tokens_equal=matched, prompts=len(seqs),
                max_logit_difference=max_diff, torch=torch.__version__, precision="CPU float32")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", nargs="+", choices=["s", "m", "l"])
    args = parser.parse_args()
    for name in args.sizes:
        result = verify(name)
        common.write_json(Path(RESULTS, name + "0", "export_check.json"), result)
        print(result, flush=True)
