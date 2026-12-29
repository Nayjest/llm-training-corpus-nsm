"""Cross-check exported rows against the actual batch ledger, then build the tables."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from nsm.core.dialogue import CODES, OPS, held, replay
from nsm.core.dialogue.split import family
from nsm.core.dialogue.words import MOVES, normalize, words
from training.common import DATASETS, sha256 as file_digest


def records(path):
    with path.open(encoding="utf-8") as src:
        for line in src:
            yield json.loads(line)


def scene(row):
    return tuple(tuple(i) if isinstance(i, list) else i for i in row["scene"])


def cell(row):
    return f"{row['code']}/{row['operation']}"


def focus(row):
    at = row["focus"] * 2
    return tuple(m["content"] for m in row["messages"][at:at+2])


def numeric_keys(row):
    """Check the numbers in the visible story, including hypothetical replacements."""
    key = scene(row)
    if key[0] == "series":
        yield family(key)
    if key[0] != "transfer":
        return
    story, = [line for line in row["messages"][0]["content"].splitlines() if len(re.findall(r"\d+", line)) == 3]
    x, y, z = map(int, re.findall(r"\d+", story))
    if key != ("transfer", *sorted((x, y)), z):
        raise ValueError(f"transfer key disagrees with visible amounts: {row}")
    yield key
    if row["operation"] == "what_if":
        code = row["code"]
        move, slots, _ = replay.parse(code, replay.requests(code, "stock"), focus(row)[0])
        if move == "instead":
            yield (*key[:-1], int(slots["n"]))


def pronouns(row, counts):
    """Compare like for like: a pronoun directly after a question about the total."""
    if row["scene"][0] != "transfer":
        return
    code = row["code"]
    vocab = words(code)
    messages = row["messages"]
    for i in range(2, len(messages), 2):
        text = messages[i]["content"]
        if text not in vocab["other_m"] and text not in vocab["other_f"]:
            continue
        previous = messages[i-2]["content"].splitlines()
        if not any(line in vocab["total"] for line in previous):
            continue
        if messages[i+1]["content"][:-1].isdigit():
            counts["answered"] += 1
        else:
            counts["asked"] += 1
            counts["later"] += i > 2
            move, _, _ = replay.parse(code, replay.requests(code, "stock"), messages[i+2]["content"])
            counts["resolved_by_name"] += move == "resolve"


def check_order(path, training_keys, probe_numbers):
    groups = defaultdict(list)
    for pair in records(path):
        a, b = pair
        for row in pair:
            probe_numbers.update(numeric_keys(row))
        if (scene(a) != scene(b) or not held(scene(a)) or scene(a) in training_keys
                or focus(a)[0] != focus(b)[0] or focus(a)[1] == focus(b)[1]):
            raise ValueError(f"invalid direction contrast {pair}")
        groups[a["code"], scene(a)].append(pair)
    counts = Counter()
    for (code, _), group in groups.items():
        first, second, swapped, last = group
        for i in range(2):
            if (focus(first[i]) != focus(last[i]) or focus(second[i]) != focus(swapped[i])
                    or first[i]["messages"][0] != swapped[i]["messages"][0]):
                raise ValueError("answer changed with question order")
        counts[code] += 1
    if any(counts[c] < 512 for c in CODES):
        raise ValueError("missing order contrasts")
    return dict(sha256=file_digest(path), scenes=dict(counts))


def check(folder, probe, stats, order):
    seen, keys = set(), set()
    train_numbers, probe_numbers = set(), set()
    references = defaultdict(Counter)
    sizes, pairs = Counter(), Counter()
    samples, contrasts = {}, {}
    shapes = defaultdict(set)
    reserved = defaultdict(set)
    patterns, release = {}, {}
    for code in CODES:
        for k, forms in words(code).items():
            if k in MOVES:
                reserved[code].add(normalize(forms[-1]))
                forms = forms[:-1]
            shapes[code].update(map(normalize, forms))
        if shapes[code] & reserved[code]:
            raise ValueError(f"{code}: shared form")
        # Even release replay must not supply a reserved request. Check complete > lines.
        patterns[code] = re.compile("|".join(x.replace("slot", ".+?") for x in sorted(reserved[code])))
        with (DATASETS / code / "train.txt").open(encoding="utf-8") as src:
            prompts = {line[2:].strip() for line in src if line.startswith("> ")}
        if any(patterns[code].fullmatch(normalize(p)) for p in prompts):
            raise ValueError(f"{code}: release overlaps the reserved forms")
        release[code] = len(prompts)
    for row in records(folder / "train.jsonl"):
        key = cell(row)
        sizes[key] += 1
        samples.setdefault(key, row)
        signature = sha256(repr(row["messages"][:-1]).encode()).digest()
        if any(patterns[row["code"]].fullmatch(normalize(m["content"])) for m in row["messages"][2::2]):
            raise ValueError(f"reserved request seen during training: {row}")
        if signature in seen or held(scene(row)):
            raise ValueError(f"duplicate prompt or held scene: {row}")
        seen.add(signature)
        keys.add(scene(row))
        train_numbers.update(numeric_keys(row))
        pronouns(row, references[row["code"]])
    for a, b in records(probe):
        key = cell(a)
        if (key != cell(b) or scene(a) != scene(b) or scene(a) in keys or not held(scene(a))
                or a["focus"] != b["focus"] or focus(a)[0] != focus(b)[0] or focus(a)[1] == focus(b)[1]
                or a["messages"][0] == b["messages"][0]):
            raise ValueError(f"invalid probe pair: {a}, {b}")
        if not patterns[a["code"]].fullmatch(normalize(focus(a)[0])):
            raise ValueError(f"unreserved probe request: {a}")
        pairs[key] += 1
        contrasts.setdefault(key, [a, b])
        for row in (a, b):
            probe_numbers.update(numeric_keys(row))
    order_check = check_order(order, keys, probe_numbers)
    if train_numbers & probe_numbers:
        raise ValueError("arithmetic family shared by training and probes")
    for code in CODES:
        ref = references[code]
        if not (0 < ref["resolved_by_name"] <= ref["asked"] and 0 < ref["later"] < ref["asked"]
                and .4 <= ref["asked"] / (ref["asked"] + ref["answered"]) <= .6):
            raise ValueError(f"missing or imbalanced pronoun contexts for {code}: {ref}")
        for op in OPS:
            key = f"{code}/{op}"
            entry = stats["cells"][key]
            if sizes[key] != entry["records"] or pairs[key] < 512 or min(entry["scenes"], sizes[key]) < 2000:
                raise ValueError(f"incomplete {key}")
    return dict(train=file_digest(folder / "train.jsonl"), probe=file_digest(probe),
                unique_prompts=len(seen), unique_scenes=len(keys), pairs=dict(pairs),
                numeric_families={part: Counter(sorted(k[0] for k in group)) for part, group in
                                  [("train", train_numbers), ("probe", probe_numbers)]},
                pronouns=dict(references), release_lines=release, samples=samples, contrasts=contrasts,
                order=order_check)


def render(result, evidence):
    d = result["dialogue"]
    cells = d["cells"]
    title = "# Packed dialogue counts\n\n"
    text = [title + f"Release {result['dataset']}, seed {result['seed']}, "
            f"{result['batches']:,} batches of {result['config']['train']['batch']} rows. "
            f"{result['targets']:,} supervised tokens across the whole chat phase. "
            f"Fresh dialogues occupy {d['rows']:,}/{result['rows']:,} rows ({d['share']:.2%}) "
            f"and {d['targets']:,} targets ({d['targets']/result['targets']:.2%}), "
            f"including {d['focal_targets']:,} on the indexed moves. "
            f"The older insertion stream adds {result['instructions']['records']} records separately.\n",
            f"{evidence['unique_prompts']:,} unique training prompts, "
            f"{evidence['unique_scenes']:,} distinct scene keys globally. "
            f"{sum(evidence['pairs'].values()):,} held pairs. "
            f"The order test crosses question order with transfer direction in "
            f"{sum(evidence['order']['scenes'].values()):,} scenes.\n"]
    drops, turns = Counter(), Counter()
    for entry in cells.values():
        drops.update(entry["rejected"])
        turns.update(entry["turns"])
    text.extend([f"The sampler rejected {drops['wrong_split_or_degenerate']:,} draws for split or scene constraints, "
                 f"{drops['duplicate']:,} for duplication and {drops['release_probe']:,} for held release content. "
                 f"{drops['length']:,} exceeded context. "
                 f"Checked {sum(evidence['release_lines'].values()):,} distinct release request lines.\n",
                 f"{sum(x['short'] for x in cells.values()):,} indexed requests contain at most three words. "
                 f"{sum(n for t,n in turns.items() if int(t) >= 5):,} dialogues have five or more user turns.\n",
                 "| Language | Records | All assistant targets | Indexed targets |",
                 "|---|---:|---:|---:|"])
    for code in CODES:
        group = [cells[f"{code}/{op}"] for op in OPS]
        text.append(f"| {code} | {sum(row['records'] for row in group):,} | "
                    f"{sum(row['targets'] for row in group):,} | {sum(row['focal_targets'] for row in group):,} |")
    text.extend(["", "## Pronouns immediately after a total\n",
                 "| Language | Answer directly | Ask which person | Asked after turn 2 | Resolved by name alone |",
                 "|---|---:|---:|---:|---:|"])
    for code in CODES:
        ref = evidence["pronouns"][code]
        text.append(f"| {code} | {ref['answered']} | {ref['asked']} | {ref['later']} | {ref['resolved_by_name']} |")
    numeric = evidence["numeric_families"]
    text.extend(["", "## Numeric families shared across languages\n",
                 "Training and both probes have no family in common. Transfer triples include the substituted "
                 "amount in hypothetical requests. Series use the step and starting residue.\n",
                 "| Family | Training | Probes combined |", "|---|---:|---:|"])
    for key in ("transfer", "series"):
        text.append(f"| {key} | {numeric['train'][key]} | {numeric['probe'][key]} |")
    text.append("")
    for field, heading in [
            ("records", "Complete dialogues"), ("targets", "All assistant targets including end markers"),
            ("focal_targets", "Targets on the indexed reply only"), ("scenes", "Canonical scene keys"),
            ("frames", "Normalized user dialogue forms"), ("moves", "Normalized indexed user forms"),
            ("replies", "Distinct verbatim indexed replies"), ("short", "Indexed requests up to three words")]:
        text.extend([f"## {heading}\n", "| Operation | " + " | ".join(CODES) + " |", "|---|" + "---:|"*len(CODES)])
        for op in OPS:
            text.append(f"| {op} | " + " | ".join(str(cells[f"{code}/{op}"][field]) for code in CODES) + " |")
        text.append("")
    return "\n".join(text)


def examples(evidence):
    lines = ["# First delivered example per language and move", "",
             "The number in each heading is the user turn under test, starting at one.",
             "User turns begin with > and assistant replies with <.", ""]
    for code in CODES:
        lines.extend([f"## {code}", ""])
        for op in OPS:
            row = evidence["samples"][f"{code}/{op}"]
            lines.extend([f"### {op} · {row['focus']+1}", "", "```text"])
            for message in row["messages"]:
                mark = "> " if message["role"] == "user" else "< "
                lines.append(mark + message["content"].replace("\n", "\n  "))
            lines.extend(["```", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("order", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = (args.audit / "audit.json").read_text("utf-8")
    result = json.loads(source)
    evidence = check(args.audit, args.probe, result["dialogue"], args.order)
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "audit.json").write_text(source, encoding="utf-8", newline="\n")
    (args.out / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8", newline="\n")
    (args.out / "counts.md").write_text(render(result, evidence), encoding="utf-8", newline="\n")
    (args.out / "examples.md").write_text(examples(evidence), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
