"""Audit the matched training, latency and generation records. Regrade all raw answers."""
from collections import Counter
import gzip
import json
from statistics import mean, median
import sys

from experiments.vg6lab import run

ROOT = run.HERE / "results"


def read(path):
    if not path.exists() and path.name == "input.json":
        with gzip.open(path.with_suffix(".json.gz"), "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_bytes())


def path(size, name):
    task = "vg5" if name in ("adaptive", "recur") else name
    return ROOT / f"{size}-{task}" / f"{size}-{name}"


def timing():
    data = read(run.HERE / "speed" / "gpu.json")
    print("GPU", data['gpu'], data['torch'], data.get('errors'), data.get('numeric_error'))
    if "checks" in data:
        assert len(data["checks"]) == 3 and all(c['active'] for c in data["checks"])
        print("max relative L2", max(c[k]['rel_l2'] for c in data["checks"] for k in ('y', 'dx', 'dw', 'dtaps')))
    summaries = {}
    for size, rec in data["sizes"].items():
        rates = rec['medians']
        for arm, value in rates.items():
            windows = rec['timings'][arm]
            assert len(windows) == len(rates)
            assert median(32*511*24/w['seconds'] for w in windows) == value
            summaries.setdefault(arm, []).append(100*(value/rates['vg5']-1))
        print(size, rec['telemetry'], {a:round(v) for a,v in rates.items()})
    for arm, changes in summaries.items():
        print(arm, *(round(x, 2) for x in changes), "mean", round(mean(changes), 2))

    release = read(run.HERE / "release" / "vg51.json")
    assert release["cuda_test"] and set(release["sizes"]) == set("sml")
    changes = []
    for size, rec in release["sizes"].items():
        rates = rec["medians"]
        for version in ("5", "5.1"):
            windows = rec["timings"][version]
            assert len(windows) == 6 and median(32*511*24/w["seconds"] for w in windows) == rates[version]
        changes.append(100*(rates["5.1"]/rates["5"]-1))
        print(size, round(rates["5"]), round(rates["5.1"]), round(changes[-1], 2))
    print("production", round(mean(changes), 2))

    final = read(run.HERE / "release" / "vg6.json")
    assert final["cuda_test"] and set(final["sizes"]) == set("sml")
    changes = {"5": [], "5.1": []}
    for size, rec in final["sizes"].items():
        rates = rec["medians"]
        for version in ("5", "5.1", "6"):
            windows = rec["timings"][version]
            assert len(windows) == 6 and median(32*511*24/w["seconds"] for w in windows) == rates[version]
        for version in changes:
            changes[version].append(100*(rates["6"]/rates[version]-1))
        print(size, [round(rates[v]) for v in ("5", "5.1", "6")], rec["telemetry"])
    for version, ratios in changes.items():
        print(f"vg6 vs vg{version}", [round(x, 2) for x in ratios], "avg", round(mean(ratios), 2))


def score(folder, items, prompts):
    with gzip.open(folder / "answers.json.gz", "rt", encoding="utf-8") as f:
        packet = json.load(f)
    assert packet["prompts_sha256"] == run.digest(prompts)
    assert len(packet["answers"]) == len(packet["ended"]) == len(items) == 2818
    rows = run.bench.score(items, packet["answers"], packet["ended"])
    grades = dict(**run.bench.totals(rows), ended=sum(packet["ended"]))
    return packet, rows, grades


def verify(meta, rec, baseline):
    assert meta["seed"] == 0 and meta["dataset"] == "0.36.0" and meta["vocab"] == 8192
    assert {k:v for k,v in meta.items() if k != 'prepare_s'} == baseline
    assert rec["inputs_sha"] == meta["inputs_sha"]
    assert rec["steps"] == sum(meta["counts"]) == sum(e["steps"] for e in rec["epochs"])
    assert [row["steps"] for row in rec["epochs"]] == meta["counts"] and len(meta['counts']) == 10
    assert rec["chat"]["steps"] == meta["chat_steps"]
    assert rec["text_tokens"] == sum(e["tokens"] for e in rec["epochs"])
    assert rec["backend"] == rec["text_ce"] == "triton"
    assert rec['cache']['tested'] == 12


def differences(old, new):
    diff = [int(y["passed"])-int(x["passed"]) for x,y in zip(old,new,strict=True)]
    changes = {}
    for field in ('lang','skill','generalizes'):
        counts = Counter()
        for row, d in zip(old, diff, strict=True):
            if row.get(field):
                counts[row[field]] += d
        changes[field] = dict(sorted(counts.items()))
    return dict(gained=diff.count(1), lost=diff.count(-1), difference=sum(diff), changes=changes)


def analyze(partial=False):
    items, prompts = run.cases()
    baseline, uniform, records = None, None, {}
    arms = [*run.ARMS, "recur", "adaptive"]
    for size in "sml":
        refs = {}
        for arm in arms:
            folder = path(size, arm)
            final = folder / ("policy.json" if arm == "adaptive" else "done.json")
            if partial and not final.exists():
                continue
            rec = read(final)
            packet, rows, graded = score(folder, items, prompts)
            assert graded == rec["score"]
            passed = graded["all"]["passed"]
            print(size, arm, passed, end=' ', flush=True)
            data = dict(passed=passed, ended=graded["ended"])
            if arm == "adaptive":
                policy = read(folder / 'confidence.json')
                assert policy["threshold"] == rec["threshold"] == .60
                which = [p < .60 for p in policy['top1']]
                assert len(which) == len(prompts) and sum(which) == rec["repeat"]
                for key in ('answers','ended'):
                    assert packet[key] == [refs["recur" if flag else "vg5"][0][key][i]
                                           for i, flag in enumerate(which)]
                data['repeat'] = rec["repeat"]
            else:
                meta = read(path(size,"vg5" if arm=="recur" else arm)/"input.json")
                if baseline is None:
                    baseline = {k:v for k,v in meta.items() if k != 'prepare_s'}
                    uniform = {k:rec[k] for k in ("gpu","torch","generation_batch","text_tokens")}
                    uniform['chat_tokens'] = rec['chat']['tokens']
                verify(meta, rec, baseline)
                data['gpu_tolerance'] = max(rec['cache']['relative']) < .001
                cpu = read(folder / 'cpu.json')
                assert max(cpu['relative']) < .001 and cpu['top1'] == cpu['tested'] == 12
                if arm == "recur":
                    assert cpu["weights_sha256"] == records["vg5"][size]["cpu"]["weights_sha256"]
                data['cpu'] = cpu
                assert rec['name'] == folder.name
                assert dict(chat_tokens=rec['chat']['tokens'],
                            **{k:rec[k] for k in ("gpu","torch","generation_batch","text_tokens")}) == uniform
                transfer = read(folder / "transfer.json")
                data.update(params=rec["params"], rank=transfer["rank"]["all"]["source"]["accuracy"],
                            exact=transfer["exact"]["all"]["source"]["accuracy"], cache=rec["cache"])
                if arm in ("vg5","recur"):
                    data["decode_seconds"] = median(rec["decode"])
                if arm == "recur":
                    data["decode_change"] = data["decode_seconds"]/records["vg5"][size]["decode_seconds"] - 1
            if arm == "vg5":
                data["difference"] = 0
            elif "vg5" in refs:
                if arm != "adaptive":
                    n = records["vg5"][size]["params"]
                    assert .999 * n <= data["params"] <= n
                data.update(differences(refs["vg5"][1], rows))
                assert data["difference"] == passed - records["vg5"][size]["passed"]
            print(data.get("difference","control pending"))
            refs[arm] = (packet, rows)
            records.setdefault(arm, {})[size] = data
    if partial:
        return
    summary = {}
    for arm in arms:
        sample = list(records[arm].values())
        assert len(sample) == 3
        avg = mean(x['passed'] for x in sample)
        summary[arm] = dict(mean=avg, delta=mean(x['difference'] for x in sample), accuracy=avg/len(items))
        if arm != "adaptive":
            summary[arm]["rank"] = mean(x['rank'] for x in sample)
        print(arm, summary[arm])
    probes = [x for arm, sizes in records.items() if arm != 'adaptive' for x in sizes.values()]
    print("GPU <0.001", sum(x['gpu_tolerance'] for x in probes), "/", len(probes),
          "top1", sum(x['cache']['top1'] for x in probes), "max", max(max(x['cache']['relative']) for x in probes))
    print("CPU max", max(max(x['cpu']['relative']) for x in probes))
    selected = max(run.ARMS, key=lambda a:summary[a]['mean'])
    print("Selected training arm", selected)
    run.dump(run.HERE / "comparison.json", dict(summary=summary, sizes=records, selected=selected,
             uniform=uniform, inputs_sha=baseline['inputs_sha'], tokenizer=baseline['tokenizer']['tokenizer_sha256']))


if __name__ == "__main__":
    if "--timing" in sys.argv:
        timing()
    else:
        analyze("--partial" in sys.argv)
