"""Count fresh families and actual coverage. Optionally export complete chats or matched probes."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import chain, islice
import json
from pathlib import Path
import random

from nsm.core import kinds
from nsm.core.contrast import DOMAINS, SPLITS, binding, equivalent, journal, panels, stream
from nsm.core.contrast.surface import CODES
from nsm.core.contrast.world import library
from nsm.core.realize import Language


def inventory(code, seed):
    """Audit by registered id. New scenarios and record kinds are visible automatically."""
    lang = Language.load(code)
    lib = library()
    groups = defaultdict(list)
    for name in sorted(lib.scenarios):
        if not all(lang.supports(s, lib.actions) for s in journal.chain(name)):
            groups["unsupported_language"].append(name)
            continue
        batch = journal.sample(code, name, seed)
        if not batch:
            groups["no_safe_timeline"].append(name)
            continue
        pairs = list(batch.pairs())
        if not any(p.changed for p in pairs):
            raise ValueError(f"{code}: ineffective intervention in {name}")
        groups["timeline"].append(name)
        if any(p.axis == "branch" for p in pairs):
            groups["branch_rendered"].append(name)
            if any(p.axis == "branch" and p.changed for p in pairs):
                groups["branch_answer_changed"].append(name)
    native = {"predict": "dominoes", "mind": "moved", "grid": "horizontal comparison",
              "logic": "two chains of universal rules", "relation": "first and last move"}
    related = "episode arithmetic clock people steps pretend sequence measure numbers game".split()
    fixed = ("meaning vocabulary application known access spelling propername figure explain "
             "history geography science words hello about").split()
    groups["shared_solver"] = native
    groups["timeline_only"] = sorted(set(groups["timeline"]).difference(groups["branch_rendered"]))
    groups["related_only"] = related
    groups["lexical_or_fixed"] = fixed
    groups["other_uncovered"] = sorted(set(kinds.RECORDS).difference(native, related, fixed))
    return dict(groups)


def structure(family):
    """Conservative second count. Ignore absolute offsets and relabelling of places."""
    domain, *args = family.key
    if domain in panels.PLANS or domain in binding.TASKS:
        return (domain,)
    if domain == "dependency":
        return (domain, args[1] - args[0])
    if domain == "visit":
        return (args[1]-args[0], *(s.args[2] for trace in family.members.values() for s in trace.facts))
    if domain == "circuit":
        (x, a), (y, b) = args
        return y-x, a, b
    if domain == "space":
        return (args[1]-args[0], *(s.args[1] for trace in family.members.values() for s in trace.events))
    if domain == "belief":
        return args[-1]
    return family.key


def selected(batch):
    """Independently sample one pair per factor and outcome, including negative controls."""
    return sample_pairs(chain(batch.pairs(), batch.controls()), batch.family.id)


def extra_pairs(batch):
    """Sample held-out readings without advancing the main sampler's RNG."""
    return sample_pairs(equivalent.controls(batch), "equivalent:" + batch.family.id)


def sample_pairs(pairs, seed):
    groups = defaultdict(list)
    for p in pairs:
        groups[p.axis, p.changed].append(p)
    rng = random.Random(seed)
    for key in sorted(groups):
        p = rng.choice(groups[key])
        row = p.record()
        if rng.randrange(2):
            row["left"], row["right"] = row["right"], row["left"]
        yield row


def measure(batches, chats=None, pairs=None, extras=None):
    families, structures, stories, prompts = set(), set(), set(), set()
    counts, axes, depths, cues = Counter(), Counter(), Counter(), Counter()
    concepts, layers = Counter(), Counter()
    freq = defaultdict(Counter)
    for batch in batches:
        family = batch.family
        families.add(family.id)
        structures.add(structure(family))
        counts["batches"] += 1
        if family.key[0] == "dependency":
            counts["form_"+batch.surface.form] += 1
        if batch.surface and batch.surface.reading:
            counts["reading_"+batch.surface.reading] += 1
        for c in batch.cases:
            counts["chats"] += 1
            depths[len(c.turns)] += 1
            stories.add(c.story)
            if chats:
                print(json.dumps(c.record(), ensure_ascii=False), file=chats)
            if len(c.turns) != 1:
                continue
            q, answer = c.turns[0]
            key = c.story, q
            if key in prompts:
                raise ValueError(f"duplicate prompt {key}")
            prompts.add(key)
            items, layer = c.topics
            concepts.update(items)
            layers[layer] += 1
            freq[c.queries[0].kind][answer] += 1
            if batch.surface and c.domain != "domino":
                surface = batch.surface
                names = [surface.person(p) for p in surface.pair]
                if answer in [p["name"]+"." for p in names]:
                    cues["name_answers"] += 1
                    cues["opening_first"] += answer == names[0]["name"]+"."
                    last = max(names, key=lambda p: max(c.story.rfind(p[k]) for k in ("name", "gen", "dat")))
                    cues["last_mention"] += answer == last["name"]+"."
        outcomes = set()
        for p in batch.pairs():
            outcomes.add(p.changed)
            axes[p.axis + ("/change" if p.changed else "/same")] += 1
        if not any(outcomes) or (family.key[0] != "journal" and len(outcomes) != 2):
            raise ValueError(f"missing controls: {family.key}")
        if pairs:
            for row in selected(batch):
                print(json.dumps(row, ensure_ascii=False), file=pairs)
                counts["exported_pairs"] += 1
        if extras:
            for row in extra_pairs(batch):
                print(json.dumps(row, ensure_ascii=False), file=extras)
    return dict(counts, families=len(families), reduced_keys=len(structures), stories=len(stories),
                first_prompts=len(prompts), depths=depths, axes=axes, answers=freq, cues=cues,
                concepts=concepts, layers=layers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", default=",".join(CODES))
    parser.add_argument("--domains")
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--each", type=int, help="cap batches per domain, including each panel and binding task")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--chats", action="store_true")
    parser.add_argument("--pairs", action="store_true")
    args = parser.parse_args()
    if (args.each is not None and args.each < 1) or ((args.chats or args.pairs or args.inventory) and not args.out):
        parser.error("use positive --each and provide --out for exports")
    if args.pairs and args.split == "train":
        parser.error("evaluation pairs require --split valid or probe")
    domains = (*DOMAINS, "journal", *panels.TRAIN, *binding.TASKS)
    if args.split == "probe":
        domains = (*domains, panels.HELD)
    if args.domains:
        domains = args.domains.split(",")
        if panels.HELD in domains and args.split != "probe":
            parser.error("panel-combined belongs to the probe only")
    with ExitStack() as stack:
        def output(name, enabled):
            if enabled:
                return stack.enter_context((args.out/name).open("x", encoding="utf-8", newline="\n"))
        if args.out:
            args.out.mkdir(parents=True, exist_ok=False)
        chats = output("chats.jsonl", args.chats)
        pairs = output("pairs.jsonl", args.pairs)
        additional = args.pairs and args.split == "probe" and any(
            d in ("dependency", *equivalent.COMPARISONS) for d in domains)
        extras = output("equivalent.jsonl", additional)
        report = dict(split=args.split, seed=args.seed, cells={}, inventory={})
        for code in args.lang.split(","):
            if args.inventory:
                report["inventory"][code] = inventory(code, args.seed)
            for d in domains:
                if d in panels.PLANS or d in binding.TASKS:
                    source = panels if d in panels.PLANS else binding
                    batches = source.batches(code, d, args.seed, args.split)
                    limit = args.each  # Complete balanced practice unless explicitly capped.
                else:
                    batches = (journal.journals(code, args.seed, args.split) if d == "journal"
                               else stream(code, d, args.seed, args.split))
                    limit = args.each or 10
                result = measure(islice(batches, limit), chats, pairs, extras)
                report["cells"][code+"/"+d] = result
                print(code, d, *(f"{k}={result[k]}" for k in
                                 ("families", "reduced_keys", "stories", "first_prompts", "chats")), flush=True)
        if args.out:
            print(json.dumps(report, ensure_ascii=False, indent=2), file=output("audit.json", True))


if __name__ == "__main__":
    main()
