"""An English diagnostic on the opt-in NSM contrast stream. No language model or book input."""

import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import random
import re

from nsm.core.contrast import dependency, stream
from nsm.core.contrast.read import solve
from nsm.core.contrast.world import f
from .reader import Example, Reader


VARIANTS = ("base", "names", "object", "context", "mention", "words", "timed")
ARMS = ("plain", "mixed", "no_source", "scrambled", "beat_only")
LR = 0.15


def ordered(event, names):
    # The ranker gets two visible candidates, never a hidden role or membership bit.
    def offset(name):
        match, = re.finditer(r"\b" + re.escape(name) + r"\b", event)
        return match.start()
    return tuple(sorted(names, key=offset))


def examples(batch, variant):
    view = batch.surface
    if variant == "names":
        view = dependency.recast(view)
        variant = "base"
    names = [view.person(p)["name"] for p in "AB"]
    rows = {}
    for key, trace in batch.family.members.items():
        story = dependency.story(view, trace, variant=variant)
        source, event = story.split("\n")
        values = [trace.answers[f(k)] for k in dependency.ASKS]
        for kind, value in zip(dependency.ASKS, values, strict=True):
            query = f(kind)
            if solve(view.code, story, view.question(query)) != view.answer(query, value):
                raise ValueError(f"replay failure in {story}")
        rows[key] = Example(source, event, ordered(event, names), values[0],
                            *(view.person(p)["name"] for p in values[1:]))
    return rows


def verdict(batch):
    return batch.family.members["000"].facts[0].args[2]


def balanced(seed, split, n):
    counts = Counter()
    # This historical reader experiment learns only from previous-round verdicts.
    for b in stream("en", "dependency", seed, split, wording=1):
        if counts[verdict(b)] < n:
            counts[verdict(b)] += 1
            yield b
            if sum(counts.values()) == 2*n:
                return


def opposite(key):
    return str(1 - int(key[0])) + key[1:]


def score(groups, model, arm, variant="base"):
    totals = Counter()
    for verb, variants, edges in groups:
        rows = variants[variant]
        matches = {}
        for key, row in rows.items():
            source = row.source
            if arm == "opposite":
                source = rows[opposite(key)].source
            if arm == "no_source":
                source = ""
            rule, first, winner = model.predict(source, row.event, row.choices)
            ok = matches[key] = winner == row.winner
            totals["abstraction"] += rule == row.first_wins
            totals["roles"] += first == row.starter
            totals["winner"] += ok
            totals[verb] += ok
            totals[verb+"_n"] += 1
            totals["n"] += 1
            if variant != "base":
                base = variants["base"][key]
                _, _, other = model.predict(base.source, base.event, base.choices)
                totals["both_with_base"] += ok and other == base.winner
        for a, b, axis in edges:
            totals[axis+"_both"] += matches[a] and matches[b]
            totals[axis+"_n"] += 1
    return dict(totals)


def train(seed, steps, valid, test):
    models = {k: Reader() for k in ARMS}
    rng = random.Random(seed)
    data = iter(balanced(seed, "train", steps * 4))
    queues = {k: [] for k in dependency.VERDICTS}
    keys, memory, history = [], {}, {arm: [] for arm in ARMS}
    seen = []

    def fresh(verb):
        while not queues[verb]:
            batch = next(data)
            queues[verdict(batch)].append(batch)
        return queues[verb].pop()

    for step in range(1, steps+1):
        # Four families per update, every direction of every pair. The beat-only
        # model gets two extra fresh beat families in place of its lost families.
        beat = [fresh("beat") for _ in range(4)]
        shared = beat[:2] + [fresh("lost") for _ in range(2)]
        keys.extend(b.family.id for b in beat + shared[2:])
        base = [e for b in shared for e in examples(b, "base").values()]
        single = base[:16] + [e for b in beat[2:] for e in examples(b, "base").values()]
        mixed = [e for i, b in enumerate(shared)
                 for e in examples(b, ("base", "words", "timed")[(i+step) % 3]).values()]
        memory.update({(e.source, e.event): e.winner for e in base})
        seen.extend(base)
        for arm, model in models.items():
            rows = {"mixed": mixed, "beat_only": single}.get(arm, base)
            sources = [e.source if arm != "no_source" else "" for e in rows]
            if arm == "scrambled":
                rng.shuffle(sources)
            model.step(rows, sources, LR)
            if step == 1 or step % 4 == 0 or step == steps:
                scores = score(valid, model, arm)
                history[arm].append([step, scores["winner"], scores["n"]])
    if len(set(keys)) != len(keys):
        raise ValueError("training family repeated")
    results = {}
    for arm, model in models.items():
        variants = VARIANTS if arm in ("plain", "mixed") else ("base",)
        results[arm] = {v: score(test, model, arm, v) for v in variants}
    results["opposite"] = {"base": score(test, models["plain"], "opposite")}
    held = [e for _, vs, _ in test for e in vs["base"].values()]
    if any((e.source, e.event) in memory for e in held):
        raise ValueError("memorized application leaked")
    return dict(seed=seed, train_ids=sorted(keys), history=history, test=results,
                lookup=dict(seen_correct=sum(memory[e.source, e.event] == e.winner for e in seen),
                            seen_n=len(seen), entries=len(memory), probe_hits=0, probe_n=len(held),
                            probe_correct=sum(e.choices[0] == e.winner for e in held)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--each", type=int, default=64, help="families per source verb, per evaluation split")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    args = parser.parse_args()
    if args.steps < 1 or args.each < 1:
        parser.error("positive sample sizes required")
    report = dict(python=platform.python_version(), lang="en", steps=args.steps,
                  lr=LR, batch=32, eval_seed=101, each=args.each, seeds=args.seeds, runs=[])

    def evaluation(split, variants):
        groups, ids = [], []
        for batch in balanced(report["eval_seed"], split, args.each):
            ids.append(batch.family.id)
            groups.append((verdict(batch), {v: examples(batch, v) for v in variants}, batch.family.edges))
        report[split+"_ids"] = ids
        return groups

    valid = evaluation("valid", ("base",))
    test = evaluation("probe", VARIANTS)
    holdout = set(report["valid_ids"] + report["probe_ids"])
    if len(holdout) != 4*args.each:
        raise ValueError("evaluation overlap")
    for seed in args.seeds:
        run = train(seed, args.steps, valid, test)
        if holdout.intersection(run["train_ids"]):
            raise ValueError("training overlap")
        report["runs"].append(run)
        print(seed, {k: v["base"]["winner"] for k, v in run["test"].items()}, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
