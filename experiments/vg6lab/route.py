"""An offline adaptive-depth policy on paired predictions, with no benchmark labels as features."""
import gzip
import json
from pathlib import Path
import sys

import torch

from experiments.vg6lab import run
from training import tokenizer


THRESHOLD = .60


@torch.inference_mode()
def confidence(net, prompts, tok, eos):
    """Estimate the top probability before the first reply token in FP32 on CPU."""
    sequences = [[eos] + tok.encode(p, add_special_tokens=False).ids for p in prompts]
    ordered = sorted(range(len(prompts)), key=lambda i: len(sequences[i]))
    result = torch.zeros(len(prompts))
    for start in range(0, len(ordered), 24):
        take = ordered[start:start+24]
        part = [sequences[i] for i in take]
        x = torch.full((len(take), max(map(len, part))), eos, dtype=torch.long)
        mask = torch.zeros_like(x)
        for i, ids in enumerate(part):
            x[i, -len(ids):] = torch.tensor(ids)
            mask[i, -len(ids):] = 1
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
        logits = net(x, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1]
        result[take] = logits.softmax(-1).amax(-1)
    assert torch.isfinite(result).all() and (result > 0).all()
    return result.tolist()


def select(size, weights):
    root = run.HERE / 'results' / (size+'-vg5')
    base = root / (size+'-vg5')
    recur = root / (size+'-recur')
    out = root / (size+'-adaptive')
    out.mkdir(exist_ok=True)
    meta = json.loads((base/'input.json').read_bytes())
    tok = tokenizer.load(meta['tokenizer']['name'])
    assert tok.get_vocab_size() == meta['vocab']
    net = run.candidate(meta['configs'][size], meta['vocab'], meta['eos'], 0, 'vg5')
    net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    _, prompts = run.cases()
    prob = confidence(net.eval(), prompts, tok, meta['eos'])
    choose = [x < THRESHOLD for x in prob]
    run.dump(out/'confidence.json', dict(top1=prob, threshold=THRESHOLD))
    # No answer or reference is opened until after selection.
    packets = []
    for path in (base, recur):
        with gzip.open(path / 'answers.json.gz', 'rt', encoding='utf8') as f:
            packets.append(json.load(f))
        assert packets[-1]['prompts_sha256'] == run.digest(prompts)
    output = dict(prompts_sha256=run.digest(prompts))
    for field in ("answers", "ended"):
        output[field] = [packets[int(flag)][field][i] for i, flag in enumerate(choose)]
    with gzip.open(out / 'answers.json.gz', 'wt', encoding='utf8') as f:
        json.dump(output, f, ensure_ascii=False)
    score = run.verify(out)
    run.dump(out/'policy.json', dict(score=score, threshold=THRESHOLD, repeat=sum(choose), total=len(choose)))
    print(size, "adaptive", score["all"], "repeated", sum(choose), flush=True)


if __name__ == "__main__":
    size, path = sys.argv[1:]
    select(size, Path(path))
