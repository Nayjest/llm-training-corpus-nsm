"""Greedy exact conversation checks on pairs with the same request and different answers."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from training import common, data
from training.dialogue import chunks


def inputs(pair, tok):
    result = []
    for row in pair:
        i = 2 * row["focus"]
        messages = row["messages"]
        prompt = data.chat_prompt(messages[:i+1])
        ids = [data.eos_id(tok)] + tok.encode(prompt, add_special_tokens=False).ids
        result.append((ids, messages[i+1]["content"]))
    if (len(result) != 2 or pair[0]["messages"][2*pair[0]["focus"]] != pair[1]["messages"][2*pair[1]["focus"]]
            or result[0][1] == result[1][1]):
        raise ValueError("expected a contrast pair")
    return result


def generate(model, tok, requests):
    import torch

    end, eos = tok.token_to_id(common.END), data.eos_id(tok)
    width = max(len(ids) for ids, _ in requests)
    limit = min(80, model.config.max_position_embeddings-width)
    if limit <= 0 or any(len(tok.encode(answer, add_special_tokens=False).ids)+1 > limit for _, answer in requests):
        raise ValueError("probe exceeds context or output budget")
    tokens = torch.full((len(requests), width), eos, dtype=torch.long, device=model.device)
    mask = torch.zeros_like(tokens)
    for i, (ids, _) in enumerate(requests):
        tokens[i, -len(ids):] = torch.tensor(ids, device=model.device)
        mask[i, -len(ids):] = 1
    with torch.inference_mode():
        out = model.generate(input_ids=tokens, attention_mask=mask, max_new_tokens=limit,
                             do_sample=False, eos_token_id=[eos, end], pad_token_id=eos)
    replies = []
    for ids in out[:, width:].tolist():
        stop = next((i for i, value in enumerate(ids) if value in (end, eos)), len(ids))
        replies.append((tok.decode(ids[:stop], skip_special_tokens=False), ids[stop:stop+1] == [end]))
    return replies


def score(pairs, tok, predict):
    found = defaultdict(Counter)
    for group in chunks(pairs, 16):
        requests = [item for pair in group for item in inputs(pair, tok)]
        replies = predict(requests)
        for i, (a, b) in enumerate(group):
            row = found[a["code"] + "/" + a["operation"]]
            first, second = replies[2*i:2*i+2]
            hits = [ended and reply == answer for (reply, ended), (_, answer) in
                    zip((first, second), requests[2*i:2*i+2], strict=True)]
            row.update(pairs=1, correct=sum(hits), both=int(all(hits)), unchanged=int(first[0] == second[0]))
    return dict(found)


def main():
    from tokenizers import Tokenizer
    import torch
    from training.model import load_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("probe", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    weights = common.CHECKPOINTS / args.run / "final"
    tok = Tokenizer.from_file(str(weights / "tokenizer.json"))
    model = load_model(weights, local_files_only=True)
    model.to("cpu" if args.cpu or not torch.cuda.is_available() else "cuda").eval()
    with args.probe.open(encoding="utf-8") as src:
        result = score(map(json.loads, src), tok, lambda requests: generate(model, tok, requests))
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(dict(run=args.run, probe_sha256=common.sha256(args.probe), cells=result), out, indent=2)


if __name__ == "__main__":
    main()
