"""Independently regrade chat and verify matched packets before selecting one decoder."""
from collections import Counter
import gzip
import json
from statistics import median, mean
import sys

from experiments.binding039 import run
from training import transfer_steps


def load(path):
    return json.loads(path.read_bytes())


def grade(path, items, prompts):
    with gzip.open(path, 'rt', encoding="utf-8") as f:
        packet = json.load(f)
    assert packet["prompts_sha256"] == run.digest(prompts)
    assert len(packet["answers"]) == len(packet["ended"]) == len(items) == 2818
    rows = run.bench.score(items, packet["answers"], packet["ended"])
    return rows, dict(**run.bench.totals(rows), ended=sum(packet["ended"])), packet


def composition(path, stats):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == 9216
    report = transfer_steps.report(rows)
    assert all(stats[k] == v for k,v in report.items())
    return dict(items=report["calibrated"]["all"]["items"],
                quartets=report["calibrated"]["all"]["quartets"],
                exact=report["exact"]["all"]["items"])


def measure(size, items, prompts, truth):
    folder = run.RESULTS / "speed"
    rows = load(folder / f"{size}.json")
    packets = []
    for mode in ("sparse", "dense"):
        _, totals, packet = grade(folder / f"{size}-{mode}.json.gz", items, prompts)
        assert totals["all"]["passed"] == rows["chat"][mode]["passed"]
        packets.append(list(zip(packet["answers"],packet["ended"],strict=True)))
    original = list(zip(truth["answers"], truth["ended"],strict=True))
    assert rows["chat"]["changed"] == sum(x!=y for x,y in zip(*packets,strict=True))
    assert rows["chat"]["archive_changes"] == sum(x!=y for x,y in zip(original,packets[0],strict=True))
    for k in ("text","one","batch"):
        a,b = list(rows[k]["times"].values())
        assert len(a) == len(b) == 6 and median(a)/median(b)-1 == rows[k]["speed"]
    return rows


def main(partial=False):
    items,prompts = run.cases()
    fixture = load(run.HERE / "cpu.json")
    metadata = load(run.HERE / "control/s/input.json")
    assert metadata["dataset"] == "0.39.0" and metadata["seed"] == 0
    assert metadata["counts"] == [2500] and metadata["long_sequences"] == 9245
    assert metadata["tokenizer"]["tokenizer_sha256"] == "e8a21ea92efecd8cd3b7976c16035f71859662d3444d3d44f3880345fab07037"
    assert metadata["inputs_sha"] == "9df90c8b3950bfcaf7d5016f5b3a2168591f4d77844f522893ce69d63e00e55a"
    data, times = {}, {}
    same = checksum = None
    clock = run.RESULTS / "speed"
    for size in "sml":
        data[size] = {}
        for arm in run.ARMS:
            baseline = arm == "vg9"
            folder = run.HERE / "control" / size if baseline else run.RESULTS / (size+"-"+arm)
            if partial and not baseline and not (folder/"done.json").is_file():
                continue
            r = load(folder/"done.json")
            assert load(folder/"input.json") == metadata and r["inputs_sha"] == metadata["inputs_sha"]
            assert r["name"] == size+"-"+("twice" if baseline else arm)
            assert r["arm"] == ("twice" if baseline else arm)
            assert r["params"] == fixture[size]["parameters"]
            assert r["deterministic"] and r["backend"] == r["text_ce"] == "torch"
            assert r["steps"] == 2500 and r["chat"]["steps"] == 125
            assert r["text_tokens"] == 37381884 and r["chat"]["tokens"] == 417122
            assert r["cache"]["top1"] == r["cache"]["tested"] == 12
            system = {k:r[k] for k in ("gpu","torch","generation_batch")}
            if same is None:
                same = system
            assert same == system
            rows, totals, packet = grade(folder/"answers.json.gz", items, prompts)
            assert totals == r["score"]
            tr = load(folder/"transfer.json")
            if baseline:
                init, ref = r["initial"], rows
                if (clock/"done.json").is_file():
                    times[size] = measure(size, items, prompts, packet)
                    comp = load(clock / f"{size}-composition.json")
                    diag = composition(clock / f"{size}-steps.jsonl.gz", comp)
                else:
                    comp = diag = None
            else:
                assert r["control_sha"] == init
                if arm == "reread":
                    assert r["initial"] == init
                comp = tr["composition"]
                diag = composition(folder/"steps.jsonl.gz", comp)
            if comp:
                if checksum is None:
                    checksum = comp["suite_sha256"]
                assert comp["suite_sha256"] == checksum
            changes = [int(y["passed"])-int(x["passed"]) for x,y in zip(ref,rows,strict=True)]
            groups = {}
            for key in ("lang", "skill", "generalizes"):
                g = Counter()
                for row,d in zip(rows,changes,strict=True):
                    g[str(row.get(key))] += d
                groups[key] = dict(g.most_common())
            blocks = r["blocks"]
            assert [b["step"] for b in blocks] == list(range(250,2501,250))
            ms = median(4*(b["seconds"]-a["seconds"]) for a,b in zip(blocks,blocks[1:]))
            record = data[size][arm] = dict(passed=totals["all"]["passed"], delta=sum(changes),
                     gained=changes.count(1), lost=changes.count(-1), groups=groups,
                     rank=tr["rank"]["all"]["source"]["accuracy"], diagnostic=diag,
                     text_ms=ms, text_s=r["text_s"], chat_s=r["chat"]["seconds"])
            print(size,arm,record["passed"],record["delta"],flush=True)
    stats = {}
    lines = ["# Chat benchmark 7.0.0 on 0.39.0", "",
             "Correct whole replies out of 2,818 per model. The same [protocol](README.md) applies to all sizes.",
             "", "| Decoder | S | M | L | Mean | Change vs vg9 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for arm in run.ARMS:
        sample = [d[arm] for d in data.values() if arm in d]
        row = [arm, *(str(data[s].get(arm,{}).get("passed","—")) for s in "sml")]
        if len(sample) == 3:
            info = stats[arm] = {k:sum(r[k] for r in sample) for k in ("passed","delta","gained","lost")}
            info["rank"] = mean(r["rank"] for r in sample)
            info["mean"] = info["passed"]/3
            info["groups"] = {}
            for key in ("lang","skill","generalizes"):
                counts = Counter()
                for result in sample:
                    counts.update(result["groups"][key])
                info["groups"][key] = dict(counts.most_common())
            row.extend([f"{info['mean']:.2f}", f"{info['delta']/3:+.2f}"])
        else:
            row.extend(["—","—"])
        lines.append("| "+" | ".join(row)+" |")
    (run.HERE/"scores.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    if len(stats) == len(run.ARMS):
        winner = max(run.ARMS, key=lambda a:stats[a]["passed"])
        print("selected",winner,flush=True)
        if not partial:
            assert len(times)==3
            run.dump(run.HERE/"comparison.json",dict(selected=winner,sizes=data,summary=stats,
                     paired=times,platform=same,diagnostic_sha256=checksum))


if __name__ == "__main__":
    main("--partial" in sys.argv)
