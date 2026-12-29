"""Book cognition v2. Score complete replies separately from the original benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from training import bench, book_cases, book_evidence, common, data
from training.chat import trained_layout
from training.check_instructions import normalize

MAX_NEW = 64
BLOCK = "book_cognition_v2"


def response(item, gold, reply, ended, layout="chat"):
    """Read the whole turn. A wrong letter can obey the rule, a right word can break it."""
    text = reply.removeprefix(" ") if layout == "corpus" else reply
    valid = ended and text in ("A.", "B.")
    choice = None
    form = "unfinished" if not ended else "other"
    if ended:
        word = normalize(text)
        if word in ("a", "b"):
            choice = word.upper()
            form = "letter" if valid else "nonstandard_letter"
        elif word in (normalize(item.correct), normalize(item.other)):
            choice = gold if word == normalize(item.correct) else ("B" if gold == "A" else "A")
            form = "text"
    return dict(**asdict(item), gold=gold, reply=reply, ended=ended, form=form, choice=choice,
                format_ok=valid, content_ok=choice == gold, strict_ok=valid and choice == gold)


def totals(rows):
    """Count prompts, questions with both orders right and pairs with all four right."""
    questions = defaultdict(dict)
    for row in rows:
        key = (row["lang"], row["topic"], row["kind"])
        gold = row["gold"]
        if gold in questions[key]:
            raise ValueError("duplicate order")
        questions[key][gold] = row
    if not questions or any(set(q) != {"A", "B"} for q in questions.values()):
        raise ValueError("both option orders required")
    for q in questions.values():
        if any(q["A"][k] != q["B"][k] for k in ("case_id", "question", "correct", "other", "provenance")):
            raise ValueError("different questions across orders")
    pairs = [(lang, topic) for lang, topic, kind in questions if kind == "apply"]
    if {k[:2] for k in questions if k[2] == "reverse"} != set(pairs):
        raise ValueError("incomplete counterfactual pair")
    switched = 0
    for lang, topic in pairs:
        a, b = [questions[lang, topic, kind]["A"] for kind in ("apply", "reverse")]
        if (a["question"] == b["question"]
                or (a["correct"], a["other"], a["provenance"]) != (b["other"], b["correct"], b["provenance"])):
            raise ValueError("different options or parameters within pair")
        # With the options fixed, reversing the fact reverses the gold letter.
        for first, second in ("AB", "BA"):
            switched += (questions[lang, topic, "apply"][first]["content_ok"]
                         and questions[lang, topic, "reverse"][second]["content_ok"])
    forms = Counter(r["form"] for r in rows)
    scores = dict(prompts=len(rows), format_ok=sum(r["format_ok"] for r in rows),
                  recognized=sum(r["choice"] is not None for r in rows),
                  text_right=sum(r["form"] == "text" and r["content_ok"] for r in rows),
                  forms=dict(forms), questions=len(questions), pairs=len(pairs),
                  same_letter=sum(q["A"]["format_ok"] and q["A"]["reply"] == q["B"]["reply"]
                                  and q["B"]["format_ok"] for q in questions.values()),
                  pair_orders=2 * len(pairs), switched_content=switched)
    for metric in ("content", "strict"):
        field = metric + "_ok"
        both = {key: all(r[field] for r in q.values()) for key, q in questions.items()}
        scores[field] = sum(r[field] for r in rows)
        scores["both_" + metric] = sum(both.values())
        scores["joint_" + metric] = sum(both[l, t, "apply"] and both[l, t, "reverse"] for l, t in pairs)
    return scores


def report(rows):
    def group(field):
        parts = defaultdict(list)
        for row in rows:
            key = row[field]
            if field == "kind" and key in ("apply", "reverse"):
                key = "pair"
            parts[key].append(row)
        return {key: totals(part) for key, part in parts.items()}

    return dict(all=totals(rows), by_kind=group("kind"), by_lang=group("lang"), by_topic=group("topic"))


def generate(model, tok, items, context, batch, layout):
    import torch
    from training.model import autocast, device_of

    device = device_of(model)
    eos = data.eos_id(tok)
    end = tok.token_to_id(common.END) if layout == "chat" else eos
    if eos is None or end is None:
        raise ValueError("missing tokenizer stop tokens")
    requests = [([eos] + tok.encode(i.prompt(g, layout), add_special_tokens=False).ids, i, g)
                for i in items for g in "AB"]
    requests.sort(key=lambda t: len(t[0]))
    if len(requests[-1][0]) + MAX_NEW > context:
        raise ValueError("question exceeds model context")
    model.eval()
    rows = []
    with torch.inference_mode(), autocast(device):
        for start in range(0, len(requests), batch):
            part = requests[start:start + batch]
            width = len(part[-1][0])
            tokens = torch.full((len(part), width), eos, dtype=torch.long)
            mask = torch.zeros_like(tokens)
            for k, (seq, _, _) in enumerate(part):
                tokens[k, -len(seq):] = torch.tensor(seq)
                mask[k, -len(seq):] = 1
            made = model.generate(input_ids=tokens.to(device), attention_mask=mask.to(device),
                                  max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=eos,
                                  eos_token_id=[eos, end] if layout == "chat" else eos)
            for (_, item, gold), seq in zip(part, made[:, width:].tolist(), strict=True):
                stop = next((i for i, t in enumerate(seq) if t in (end, eos)), len(seq))
                reply = tok.decode(seq[:stop], skip_special_tokens=False)
                ended = stop < len(seq) and seq[stop] == end
                if layout == "corpus":
                    reply, newline, _ = reply.partition("\n")
                    ended = ended or bool(newline)
                rows.append(response(item, gold, reply, ended, layout))
    return rows


def evaluate(model, tok, info, out, *, weights="final", batch=32, seed=book_cases.SEED,
             corpus=None, schedule=None, questions=None, replay=False, previous=None):
    """One block for the final evaluation, training.bench and standalone replay."""
    from training.evaluate import write_rows

    langs = info["dataset"]["languages"]
    sources, items = book_cases.load(langs=[l for l in book_cases.LANGS if l in langs], seed=seed)
    if not items:
        raise ValueError("no supported language")
    layout = trained_layout(info, weights)
    digest = hashlib.sha256(json.dumps([asdict(i) for i in items], sort_keys=True).encode()).hexdigest()
    if (previous and previous["run"] == info["id"] and previous["weights"] == weights
            and previous["seed"] == info["seed"] and previous["decoder"] == common.decoder_name(info)
            and previous["version"] == info["dataset"]["version"]
            and previous["evidence"].get("manifest_sha256") == info["dataset"].get("books", {}).get("manifest_sha256")
            and previous["suite_sha256"] == digest
            and previous["tokenizer_sha256"] == info["tokenizer"]["tokenizer_sha256"]):
        # A re-bench need not ship the training collection. Keep the live schedule audit.
        evidence = previous["evidence"]
    else:
        evidence = book_evidence.for_run(info, tok, sources, weights, corpus, schedule, questions, replay)
    rows = generate(model, tok, items, info["config"]["model"]["context"], batch, layout)
    for row in rows:
        row["exposure"] = evidence["topics"][row["topic"]]
    result = dict(run=info["id"], version=info["dataset"]["version"], seed=info["seed"], weights=weights,
                  decoder=common.decoder_name(info), layout=layout, case_seed=seed, suite_sha256=digest,
                  tokenizer_sha256=info["tokenizer"]["tokenizer_sha256"], max_new=MAX_NEW, batch=batch,
                  device=str(model.device), evidence=evidence, **report(rows))
    write_rows(out, rows)
    s = result["all"]
    print(f"Book cognition v2 ({layout})  content {s['content_ok']}/{s['prompts']}  "
          f"format {s['format_ok']}/{s['prompts']}  both orders {s['both_content']}/{s['questions']}  "
          f"changed fact {s['switched_content']}/{s['pair_orders']}  "
          f"both conditions in both orders {s['joint_content']}/{s['pairs']}", flush=True)
    return result


def add_to_summary(summary, model, tok, info, out, weights="final", **kwargs):
    key = BLOCK if weights == "final" else f"{BLOCK}_{weights}"
    summary[key] = evaluate(model, tok, info, out / f"{key}.jsonl.gz", weights=weights,
                            previous=summary.get(key), **kwargs)


def evaluate_run(run, out, device, batch, seed):
    from tokenizers import Tokenizer
    from training.model import load_model

    run = (common.RUNS / run).resolve()
    info = common.read_json(run / "run.json")
    if info["status"] != "done" or info["id"] != run.name:
        raise ValueError(f"{run}: need a complete run directory")
    training = run.parents[1]
    vocab = info["tokenizer"]
    path = training / "tokenizers" / vocab["name"] / "tokenizer.json"
    if common.sha256(path) != vocab["tokenizer_sha256"]:
        raise ValueError(f"{path}: tokenizer differs from training")
    tok = Tokenizer.from_file(str(path))
    weights = training / "checkpoints" / run.name / "final"
    print(run.name, flush=True)
    model = load_model(weights, local_files_only=True).to(device)
    folder = out / run.name
    result = evaluate(model, tok, info, folder / f"{BLOCK}.jsonl.gz", batch=batch, seed=seed, replay=True)
    result["weights_sha256"] = common.sha256(weights / "model.safetensors")
    common.write_json(folder / "summary.json", result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", type=Path, nargs="*", help="run names or absolute training/runs/<id> directories")
    ap.add_argument("--case-seed", type=int, default=book_cases.SEED)
    ap.add_argument("--export", type=Path, help="save questions, answer key and generation metadata as JSONL")
    ap.add_argument("--check", action="store_true", help="check the source anchors and scan for verbatim questions")
    ap.add_argument("--datasets", type=Path, default=common.DATASETS)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", choices=["cpu", "cuda"])
    args = ap.parse_args()
    if args.batch < 1 or not (args.check or args.export or args.runs):
        ap.error("supply --check, --export or a run, and a positive batch size")
    if args.export or args.check:
        sources, items = book_cases.load(seed=args.case_seed)
        if args.check:
            book_cases.check(sources, items, args.datasets)
            print(f"{len(sources)} topics, {len(items)} questions, {2 * len(items)} prompts", flush=True)
        if args.export:
            bench.write(args.export, [asdict(i) for i in items])
    if args.runs:
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        out = args.out or common.CHECKPOINTS / f"book-cognition-v2-{args.case_seed}"
        for run in args.runs:
            evaluate_run(run, out, device, args.batch, args.case_seed)


if __name__ == "__main__":
    main()
