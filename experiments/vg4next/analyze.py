"""Paired regrade of vg4 and vg4 with residual four-tap Canon-A filters."""
from collections import Counter
import gzip
import json
from statistics import mean, median
import sys

from experiments.vg4lab import run
from experiments.vg4next.combo import CONTROL, HERE, check


def read(path):
    return json.loads(path.read_bytes())


def regrade(folder, name, items):
    data = read(folder / 'done.json')
    meta = read(folder / 'input.json')
    check(meta)
    assert data["name"] == name == folder.name
    assert data["inputs_sha"] == meta["inputs_sha"]
    assert [row["steps"] for row in data["epochs"]] == meta["counts"]
    assert data['steps'] == sum(meta["counts"])
    assert data["chat"]["steps"] == meta["chat_steps"]
    assert data["text_tokens"] == sum(row["tokens"] for row in data["epochs"]) == 506166285
    assert data["chat"]["tokens"] == 6169559
    assert data["backend"] == "triton"
    assert run.verify(folder) == data["score"]
    with gzip.open(folder / "answers.json.gz", "rt", encoding="utf-8") as f:
        packet = json.load(f)
    rows = run.bench.score(items, packet["answers"], packet["ended"])
    transfer = read(folder / 'transfer.json')
    return meta, data, rows, {k:transfer[k]["all"]["source"] for k in ("rank", "exact")}


def compare(partial=False):
    items, _ = run.cases()
    results = {}
    for size in "sml":
        dst = HERE / 'results' / size / (size + '-combo')
        if partial and not (dst / "done.json").is_file():
            continue
        assert read(dst / "cache_fix.json") == dict(recurrent_history=True, before_generation=True)
        control, = CONTROL.glob("*/" + size + "-delta")
        c, a, old, baseline = regrade(control, size+"-delta", items)
        cfg, b, new, updated = regrade(dst, size+"-combo", items)
        for key in ("configs","seed","dataset","counts","eos","vocab","tokenizer","chat_steps","chat_lr","inputs_sha"):
            assert cfg[key] == c[key], key
        for key in ("torch", "gpu", "generation_batch"):
            assert a[key] == b[key], key
        assert .999 * a['params'] <= b['params'] <= a['params']
        flips = [int(y["passed"])-int(x["passed"]) for x,y in zip(old,new,strict=True)]
        deltas = {}
        for field in ("lang", "skill", "generalizes"):
            counts = Counter()
            for row, change in zip(old,flips,strict=True):
                if row.get(field):
                    counts[row[field]] += change
            deltas[field] = dict(sorted(counts.items()))
        results[size] = dict(vg4=a['score']['all']['passed'],combo=b['score']['all']['passed'],
                             difference=sum(flips), gained=flips.count(1), lost=flips.count(-1),
                             params=[a['params'], b['params']],changes=deltas,
                             ended=[a['score']['ended'],b['score']['ended']],
                             transfer=dict(vg4=baseline,combo=updated))
        print(size, results[size]["vg4"],results[size]["combo"],sum(flips),flush=True)
    if not partial:
        summary = {k:mean(r[k] for r in results.values()) for k in ("vg4","combo","difference")}
        summary['selected'] = "combo" if summary["difference"] > 0 else "vg4"
        print(summary)
        run.dump(HERE / 'comparison.json', dict(sizes=results, summary=summary))


def timings():
    bench = read(HERE / "speed" / "gpu.json")
    print("Selected CE option", bench["selected_fusion"], bench["ce"])
    for size, trials in bench["sizes"].items():
        ref = mean(t["native"]["tokens_s"] for t in trials if t['mode']=="delta" and "native" in t)
        for row in trials:
            if "error" in row:
                print(size,row["mode"],row["error"][-140:])
                continue
            vals = []
            for name in ("native","compact"):
                if name in row:
                    rate = row[name]["tokens_s"]
                    assert rate == row[name]["steps"]*32*511/median(row[name]["seconds"])
                    vals.append((round(rate),round(100*(rate/ref-1),2)))
            print(size,row["mode"],vals,row.get('vs_delta',{}).get('rel'),row.get('head_check',{}).get('changed'))


def release():
    pilot = read(HERE / "verified" / "training.json")
    final = read(HERE / "release" / "paired.json")
    assert pilot["cuda_test"] and pilot["geglu_test"] and final["cuda_test"]
    gains, gaps, original = [], [], []
    print("size  vg3.1/s  vg4/s  vg4.1/s  vs vg4 (%)  vs vg3.1 (%)  saved MiB")
    for size in "sml":
        runs = final["sizes"][size]
        rates, peaks = {}, {}
        for trial in runs.values():
            for path, rows in trial["timings"].items():
                assert len(rows) == 6 and path not in rates
                rates[path] = median(32*511*24/row["seconds"] for row in rows)
                assert rates[path] == trial["medians"][path]
                peaks[path] = max(row["peak_bytes"] for row in rows)
        ref, old, new = (rates[p] for p in ("3.1", "4", "4.1"))
        gains.append(100*(new/old-1))
        gaps.append(100*(new/ref-1))
        original.append(100*(old/ref-1))
        print(size, round(ref), round(old), round(new), round(gains[-1], 2),
              round(gaps[-1], 2), round((peaks["4"]-peaks["4.1"])/2**20, 1))
        checks = runs["4.1"]["checks"]
        assert [x["scale"] for x in checks] == [1, 5, 12]
        print("  CE max abs loss diff", max(abs(x["loss_diff"]) for x in checks),
              "max relative gradient error", max(x["rel"] for x in checks))
    print("Mean % changes vs vg4, vs vg3.1, vg4 vs vg3.1:", mean(gains), mean(gaps), mean(original))


if __name__ == "__main__":
    if "--release" in sys.argv:
        release()
    elif "--timings" in sys.argv:
        timings()
    else:
        compare("--partial" in sys.argv)
