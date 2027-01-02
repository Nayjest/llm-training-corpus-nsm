"""Regrade every generated answer and verify the screen before selecting an arm."""
from collections import Counter
import gzip
import json
from statistics import median, mean
import sys

from experiments.readout039 import run


def load(path):
    return json.loads(path.read_bytes())


def grade(folder, items, prompts):
    with gzip.open(folder / "answers.json.gz", "rt", encoding="utf-8") as f:
        packet = json.load(f)
    assert packet["prompts_sha256"] == run.digest(prompts)
    assert len(packet["answers"]) == len(packet["ended"]) == len(items) == 2818
    rows = run.bench.score(items, packet["answers"], packet["ended"])
    return rows, dict(**run.bench.totals(rows), ended=sum(packet["ended"]))


def compare(before, after):
    changes = [int(y["passed"])-int(x["passed"]) for x,y in zip(before, after, strict=True)]
    groups = {}
    for key in ("lang", "skill", "generalizes"):
        counts = Counter()
        for row, d in zip(before, changes, strict=True):
            if key in row:
                counts[str(row[key])] += d
        groups[key] = dict(sorted(counts.items()))
    return dict(gained=changes.count(1), lost=changes.count(-1), difference=sum(changes), groups=groups)


def main(partial=False):
    items, prompts = run.cases()
    fixture = load(run.HERE / "cpu.json")
    records, scores, initial = {}, {}, {}
    same = meta = None
    for size in "sml":
        scores[size], records[size] = {}, {}
        for arm in run.ARMS:
            name = f"{size}-{arm}"
            folder = run.RESULTS/name
            if partial and not (folder/"done.json").is_file():
                continue
            r = load(folder/"done.json")
            m = load(folder/"input.json")
            assert m["dataset"] == "0.39.0" and m["seed"] == 0
            assert m["counts"] == [2500] and m["long_sequences"] == 9245
            assert m["inputs_sha"] == r["inputs_sha"] == "9df90c8b3950bfcaf7d5016f5b3a2168591f4d77844f522893ce69d63e00e55a"
            assert m["tokenizer"]["tokenizer_sha256"] == "e8a21ea92efecd8cd3b7976c16035f71859662d3444d3d44f3880345fab07037"
            assert r["name"] == name and r["arm"] == arm and r["deterministic"]
            assert r["steps"] == 2500 and r["chat"]["steps"] == 125
            assert r["text_tokens"] == 37381884 and r["chat"]["tokens"] == 417122
            # Compare the actual training processes to one another within each size.
            # The CPU preflight runs on a separate Windows build of PyTorch.
            assert r["initial"] == initial.setdefault(size, r["initial"])
            assert r["params"] == fixture[size]["parameters"]
            assert r["backend"] == r["text_ce"] == "torch"
            fields = {k:r[k] for k in ("torch", "gpu", "generation_batch", "text_tokens", "inputs_sha")}
            if same is None:
                same, meta = fields, m
            assert same == fields and m == meta
            rows, totals = grade(folder, items, prompts)
            assert totals == r["score"]
            scores[size][arm] = rows
            transfer = load(folder/"transfer.json")
            blocks = r["blocks"]
            assert [b["step"] for b in blocks] == list(range(250,2501,250))
            ms = median(4*(b["seconds"]-a["seconds"]) for a,b in zip(blocks,blocks[1:]))
            rec = dict(passed=totals["all"]["passed"], ended=totals["ended"], text_s=r["text_s"],
                       warm_ms=ms, chat_s=r["chat"]["seconds"], generation_s=median(r["decode"]),
                       rank=transfer["rank"]["all"]["source"]["accuracy"],
                       exact=transfer["exact"]["all"]["source"]["accuracy"],
                       cache=r["cache"])
            if "vg81" in scores[size]:
                rec.update(compare(scores[size]["vg81"], rows))
            records[size][arm] = rec
            print(name, rec["passed"], rec.get("difference"), round(ms,2), flush=True)
    summary = {}
    for arm in run.ARMS:
        if not all(arm in records[s] and "vg81" in records[s] for s in "sml"):
            continue
        sample = [records[s][arm] for s in "sml"]
        changes = {}
        for field in ("lang", "skill", "generalizes"):
            d = Counter()
            for row in sample:
                d.update(row["groups"][field])
            changes[field] = dict(d.most_common())
        summary[arm] = dict(total=sum(x["passed"] for x in sample), mean=mean(x["passed"] for x in sample),
            delta=mean(x["difference"] for x in sample), gained=sum(x["gained"] for x in sample),
            lost=sum(x["lost"] for x in sample), rank=mean(x["rank"] for x in sample),
            exact=mean(x["exact"] for x in sample), groups=changes)
        print(arm, summary[arm]["total"], round(summary[arm]["delta"],2))
    status = ["# Correct replies out of 2,818", "",
              "Each cell is one independently regraded model. A dash means results are pending.",
              "The mean only includes arms with all three sizes. See the [protocol](README.md).", "",
              "| Arm | S | M | L | Mean | Mean difference from vg8.1 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for arm in run.ARMS:
        cells = [str(records[s].get(arm,{}).get("passed","—")) for s in "sml"]
        agg = summary.get(arm)
        cells.extend([f"{agg['mean']:.2f}", f"{agg['delta']:+.2f}"] if agg else ["—","—"])
        status.append("| " + " | ".join([arm, *cells]) + " |")
    (run.HERE/"scores.md").write_text("\n".join(status)+"\n", encoding="utf-8")
    if not partial:
        assert len(summary) == len(run.ARMS)
        winner = max(run.ARMS, key=lambda a:summary[a]["total"])
        run.dump(run.HERE / "comparison.json", dict(summary=summary, sizes=records, selected=winner,
                 uniform=same, initial=initial, tokenizer=meta["tokenizer"]["tokenizer_sha256"]))
        print("selected",winner)


if __name__ == "__main__":
    main("--partial" in sys.argv)
