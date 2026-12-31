"""Verify the shipped rotation against real train indices, layouts and packed tokens.

    python -m experiments.access_mix.verify

Count a proof only if its question AND answer appear in the packed tensors.
Use one language at a time to keep this check smaller than a training run.
"""
import argparse
from collections import Counter, defaultdict
import json
import tomllib

from nsm.core import access as source, meaning
from nsm.core.access.plan import applicable
from nsm.core.realize import Language
from training import access, access_pool, common, data, tokenizer


def coverage(code, pin, seen, base):
    db = source.inventory(Language.load(code))
    pairs = defaultdict(set)
    for q in source.schedule(db, pin["seed"]):
        text = source.render(db, q)
        if text in seen or text in base:
            pairs[text].update((f.key, q.op) for f in q.facts if q.op in applicable(f, db))
    incoming = Counter(k for c in meaning.concepts().cards.values() for k in set(c.needs))
    rare = {k for k in meaning.concepts().cards if incoming[k] <= 1}

    def summary(texts):
        covered = set().union(*(pairs[t] for t in texts))
        directions = [{f.split("/")[2] for f, op in covered if op == action}
                      for action in ("define", "recognize")]
        return dict(texts=len(texts), pairs=len(covered), rare_both=len(rare.intersection(*directions)),
                    operations=dict(sorted(Counter(op for _, op in covered).items())))

    return dict(fixed=summary(base), rotation=summary(seen))


def check(code, pin, tok, layouts, context, seed):
    kinds = data.types(code)
    fit = data.fitting(data.encode(tok, code, "train", kinds), context)
    rotation = access.Rotation(code, pin, fit, tok, context, seed, layouts)
    eos = data.eos_id(tok)
    held = {access.prompt(t) for part in ("valid", "probe") for t in common.records(code, part)}
    info = {}
    with access_pool.ensure(code, pin).open(encoding="utf-8") as file:
        for line in file:
            part, _, _, _, domain, facts, text = json.loads(line)
            if part == "train":
                info[text] = domain, facts[0].split("/")[0]
            else:
                held.add(access.prompt(text))
    seen = set()
    totals = Counter()
    for e in range(access.CYCLE):
        rows = rotation.epoch(e)
        prompts = {access.prompt(r.text) for r in rows}
        assert len(rows) == len(prompts) and not prompts & held
        seqs, _ = data.packed(rows, context, eos, seed, e, tok, layouts)
        packed = Counter()
        for row in seqs.tolist():
            start = 1
            for i, t in enumerate(row):
                if i and t == eos:
                    packed[tuple(row[start:i])] += 1
                    start = i + 1
        for r in rows:
            layout = data.layout_of(r, seed, e, layouts) if layouts else "corpus"
            ids, answers = data.variant(r, tok, layout)
            assert answers and packed[tuple(ids)] > 0
            packed[tuple(ids)] -= 1
            seen.add(r.text)
            domain, src = info[r.text]
            totals["geography"] += domain == "geography"
            totals["pos_names"] += src in ("pos", "names")
        assert not any(packed.values())
        used = int((seqs >= 0).sum()) - len(seqs)
        meta = rotation.meta["epochs"][e]
        assert used == meta["tokens"] <= meta["budget"]
        totals.update(records=len(rows), tokens=used, budget=meta["budget"])
    report = coverage(code, pin, seen, {r.text for r in rotation.fixed})
    return dict(**report, **totals, held_prompts=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="training/configs/experiments/dialogue/l-dialogue.toml")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    with open(common.config_path(args.config), "rb") as file:
        cfg = tomllib.load(file)
    d = cfg["data"]
    version = common.dataset(d["languages"])["version"]
    tok = tokenizer.load(tokenizer.for_config(cfg, version))
    pins = access_pool.pins(d)
    if set(pins) != set(d["languages"]):
        parser.error("this check needs a release with a pinned inventory in every language")
    for code, pin in pins.items():
        result = check(code, pin, tok, d.get("layouts"), cfg["model"]["context"], args.seed)
        print(json.dumps(dict(lang=code, version=version, seed=args.seed, **result)), flush=True)


if __name__ == "__main__":
    main()
