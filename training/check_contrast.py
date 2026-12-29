"""Check both sides of held-out pairs from nsm.contrast, as fresh, independent chats."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from nsm.core.contrast.read import validate
from nsm.core.contrast.world import Family
from training import common, data
from training.check_dialogue import generate
from training.dialogue import chunks


def inputs(pair, tok):
    a, b = pair["left"], pair["right"]
    if (a["split"] not in ("valid", "probe")
            or any(a[k] != b[k] for k in ("family", "code", "split", "domain"))
            or a["messages"][0] == b["messages"][0]):
        raise ValueError("unmatched or training pair")
    result = []
    for row in (a, b):
        Family.from_record(row)
        chat = row["messages"]
        if len(chat) != 2:
            raise ValueError("expected an independent first question")
        validate(row["code"], chat)
        prompt = data.chat_prompt(chat[:1])
        ids = [data.eos_id(tok)] + tok.encode(prompt, add_special_tokens=False).ids
        result.append((ids, chat[1]["content"]))
    if (result[0][1] != result[1][1]) != pair["changed"]:
        raise ValueError("incorrect contrast label")
    return result


def fits(items, tok, context):
    return all(len(ids) + 80 <= context and len(tok.encode(gold, add_special_tokens=False).ids) < 80
               for ids, gold in items)


def score(pairs, tok, predict, context):
    cells = defaultdict(Counter)
    for group in chunks(pairs, 16):
        keys, requests = [], []
        for pair in group:
            row = pair["left"]
            key = "/".join([row["code"], row["domain"], pair["axis"], "change" if pair["changed"] else "same"])
            items = inputs(pair, tok)
            # Same limit for both members. Never trim away part of a history.
            if not fits(items, tok, context):
                cells[key]["over_budget"] += 1
                continue
            keys.append(key)
            requests.extend(items)
        if not requests:
            continue
        replies = predict(requests)
        if len(replies) != len(requests):
            raise ValueError("missing prediction")
        for i, key in enumerate(keys):
            a, b = replies[2*i:2*i+2]
            hits = [ended and reply == answer for (reply, ended), (_, answer) in
                    zip((a, b), requests[2*i:2*i+2], strict=True)]
            cells[key].update(pairs=1, correct=sum(hits), both=int(all(hits)), unchanged=int(a[0] == b[0]))
    return dict(cells)


def main():
    from tokenizers import Tokenizer
    from training.model import load_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("pairs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    weights = common.CHECKPOINTS / args.run / "final"
    tok = Tokenizer.from_file(str(weights/"tokenizer.json"))
    model = load_model(weights, local_files_only=True).to("cpu").eval()
    with args.pairs.open(encoding="utf-8") as src:
        cells = score(map(json.loads, src), tok, lambda items: generate(model, tok, items),
                      model.config.max_position_embeddings)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(dict(run=args.run, sha256=common.sha256(args.pairs), cells=cells), out, indent=2)


if __name__ == "__main__":
    main()
