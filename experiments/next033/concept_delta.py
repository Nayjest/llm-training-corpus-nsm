"""Audit the L concept regression on the 0.33.0 release used by decoder033."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from training import common

HERE = Path(__file__).parent
SOURCE = HERE.parent / "decoder033"
SUMMARY = HERE / "concept_delta.json"
ARMS = ("vg1", "vg2")
CONCEPTS = "db4090d34b4d9c49d42d8d49ba12b78ffb85164f79c8668bc7790bacaa4d0c5e"


def verify(ok, reason):
    if not ok:
        raise ValueError(reason)


def operations(items, cache):
    """Match the exact split, prompt and answer to the released generator's first proof."""
    languages = common.stats()["languages"]
    wanted = {(q["lang"], q["split"], f'> {q["question"]}\n< {q["gold"]}') for q in items}
    found = {}
    for lang in sorted({q["lang"] for q in items}):
        pin = languages[lang]["access_pool"]
        path = cache / f'{lang}-{pin["sha256"]}.jsonl'
        if path.is_file():
            content = path.read_bytes()
        else:
            from nsm.core.access.pool import build
            content, _ = build(lang, pin["seed"])
        verify(hashlib.sha256(content).hexdigest() == pin["sha256"], f"inventory {lang}")
        for line in content.splitlines():
            split, _, _, op, _, facts, text = json.loads(line)
            key = lang, split, text.strip()
            if key in wanted:
                verify(key not in found, "a held item has multiple records")
                found[key] = op, facts
    verify(len(wanted) == len(found) == len(items) == 882, "case alignment")
    return [found[q["lang"], q["split"], f'> {q["question"]}\n< {q["gold"]}'] for q in items]


def probe(root, arm, items):
    """CPU teacher forcing of each complete gold reply including the end of turn."""
    import torch
    from tokenizers import Tokenizer
    from training import data
    from training.model import load_model

    torch.set_num_threads(2)
    meta = common.read_json(SOURCE / "results/l" / arm / "run.json")
    folder = root / "training/checkpoints" / meta["run"] / "final"
    verify(common.sha256(folder / "model.safetensors") == meta["weights_sha256"], "weights")
    tok_path = root / "training/tokenizers" / "bpe8k-de-en-es-fr-pl-uk-d0.33.0-chat-digits/tokenizer.json"
    verify(common.sha256(tok_path) == meta["tokenizer"], "tokenizer")
    tok = Tokenizer.from_file(str(tok_path))
    net = load_model(folder, local_files_only=True).float().cpu().eval()
    verify(net.config.ffn_activation == meta["activation"], "activation")
    eos = data.eos_id(tok)
    cases = []
    for i, q in enumerate(items):
        prompt = data.chat_prompt([{"role": "user", "content": q["question"]}])
        prefix = [eos] + tok.encode(prompt, add_special_tokens=False).ids
        gold = tok.encode(q["gold"] + common.END, add_special_tokens=False).ids
        verify(gold[-1] == tok.token_to_id(common.END), "end of turn")
        cases.append((i, prefix, gold))
    cases.sort(key=lambda c: len(c[1]) + len(c[2]))
    values = {}
    with torch.inference_mode():
        for start in range(0, len(cases), 16):
            batch = cases[start:start + 16]
            width = max(len(p) + len(g) for _, p, g in batch)
            # Right padding follows the gold spans, so causal attention cannot read it.
            ids = torch.full((len(batch), width), eos, dtype=torch.long)
            target = torch.full_like(ids, -100)
            for k, (_, p, g) in enumerate(batch):
                end = len(p) + len(g)
                ids[k, :end] = torch.tensor(p + g)
                target[k, len(p)-1:end-1] = torch.tensor(g)
            hidden = net.model(input_ids=ids, use_cache=False).last_hidden_state
            mask = target != -100
            logits = net.lm_head(hidden[mask])
            loss = torch.nn.functional.cross_entropy(logits, target[mask], reduction="none")
            verify(bool(torch.isfinite(loss).all()), "nonfinite loss")
            for (i, _, g), ll in zip(batch, loss.split([len(g) for _, _, g in batch]), strict=True):
                values[i] = (len(g), float(ll.sum()))
    return [values[i] for i in range(len(items))]


def normalized(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFC", text).casefold())


def grouped(ops):
    main = ("verify", "unknown", "multiply", "property", "context", "compare")
    groups = {"all": list(range(len(ops)))}
    for key in main:
        groups[key] = [i for i, (op, _) in enumerate(ops) if op == key]
    groups["other"] = [i for i, (op, _) in enumerate(ops) if op not in main]
    groups["hidden_decidable"] = [i for i, (op, f) in enumerate(ops) if op == "verify" and len(f) == 2]
    relations = {"network/act/invention/invent", "network/does/inventor/invent"}
    groups["invent"] = [i for i, (op, f) in enumerate(ops)
                        if op in ("property", "reverse") and f[0] in relations]
    return groups


def compare(items, ops, models=None):
    rows = {arm: common.read_json(SOURCE / "results/l" / arm / "answers.json")["concepts"] for arm in ARMS}
    verify(all(len(x) == len(items) for x in rows.values()), "answers")
    gold = [q["gold"] for q in items]
    texts = {arm: [a.strip() for a, _ in rows[arm]] for arm in ARMS}
    hits = {arm: {i for i, g in enumerate(gold) if texts[arm][i] == g} for arm in ARMS}
    verify([len(hits[k]) for k in ARMS] == [233, 219], "L controls")
    gains = hits["vg2"] - hits["vg1"]
    losses = hits["vg1"] - hits["vg2"]
    groups = grouped(ops)
    unknown = {gold[i] for i in groups["unknown"]}
    ll = {}
    if models:
        ll = {arm: probe(root, arm, items) for arm, root in zip(ARMS, models, strict=True)}
        verify([n for n, _ in ll["vg1"]] == [n for n, _ in ll["vg2"]], "different token counts")
    out = {}
    for key, ids in groups.items():
        out[key] = dict(n=len(ids), vg1=len(hits["vg1"].intersection(ids)), vg2=len(hits["vg2"].intersection(ids)),
                        gained=len(gains.intersection(ids)), lost=len(losses.intersection(ids)))
        if ll:
            count = sum(ll["vg1"][i][0] for i in ids)
            out[key]["gold_tokens"] = count
            out[key]["nats_per_token"] = {arm: round(sum(ll[arm][i][1] for i in ids)/count, 4) for arm in ARMS}
    out["both_end_on_changed_hits"] = sum(all(rows[k][i][1] for k in ARMS) for i in gains | losses)
    out["additional_hits_ignoring_case_and_punctuation"] = {
        k: sum(normalized(a) == normalized(g) and a != g for a, g in zip(texts[k], gold)) for k in ARMS}
    out["unknown_given_decidable"] = {
        k: sum(texts[k][i] in unknown for i in groups["hidden_decidable"]) for k in ARMS}
    out["counts_by_gold"] = {}
    for g in sorted({gold[i] for i in groups["multiply"]}):
        ids = [i for i in groups["multiply"] if gold[i] == g]
        out["counts_by_gold"][g] = {k: dict(Counter(texts[k][i] for i in ids)) for k in ARMS}
    out["invent_by_size"] = {}
    for size in "sml":
        record = out["invent_by_size"][size] = {}
        for arm in ARMS:
            answers = common.read_json(SOURCE / "results" / size / arm / "answers.json")["concepts"]
            record[arm] = sum(answers[i][0].strip() == gold[i] for i in groups["invent"])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=common.CHECKPOINTS / "_access")
    parser.add_argument("--models", nargs=2, type=Path, metavar=("VG1_ROOT", "VG2_ROOT"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    items = common.read_json(SOURCE / "access.json")
    verify(hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest() == CONCEPTS, "benchmark")
    ops = operations(items, args.cache)
    results = compare(items, ops, args.models)
    if args.check:
        expected = common.read_json(SUMMARY)
        for key in grouped(ops):
            ref = expected[key].pop("nats_per_token")
            if args.models:
                got = results[key].pop("nats_per_token")
                verify(all(abs(got[arm] - ref[arm]) <= .0002 for arm in ARMS), key)
            else:
                expected[key].pop("gold_tokens")
        verify(results == expected, "archived comparison changed")
        print("Verified L scores" + (" and CPU losses." if args.models else "."))
    else:
        print(json.dumps(results, ensure_ascii=False, indent=2))
