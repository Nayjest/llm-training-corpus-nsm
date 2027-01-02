"""Audit the matched training, latency and generation records. Regrade all raw answers."""
from collections import Counter
import gzip
import json
from statistics import mean, median
import sys

from experiments.refine039 import run, steps

ROOT = run.HERE / "screen"


def read(path):
    if not path.exists() and path.name == "input.json":
        with gzip.open(path.with_suffix(".json.gz"), "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_bytes())


def path(size, name):
    return ROOT / f"{size}-{name}" / f"{size}-{name}"


def timing():
    report = read(run.HERE / "speed" / "gpu.json")
    assert report["cuda_test"]
    rates = {}
    for size in "sml":
        rec = report["sizes"][size]
        for arm in steps.ARMS:
            samples = rec["timings"][arm]
            assert len(samples) == 8
            speed = median(32*511*24 / block["seconds"] for block in samples)
            assert abs(speed - rec["medians"][arm]) < 1e-5
            rates.setdefault(arm, {})[size] = speed
    for arm, row in rates.items():
        changes = [100 * (speed / rates["vg7"][size] - 1) for size, speed in row.items()]
        print(arm, [round(v) for v in row.values()], [round(x, 2) for x in changes], round(mean(changes), 2))
    return rates


def score(folder, items, prompts):
    with gzip.open(folder / "answers.json.gz", "rt", encoding="utf-8") as f:
        packet = json.load(f)
    assert packet["prompts_sha256"] == run.digest(prompts)
    assert len(packet["answers"]) == len(packet["ended"]) == len(items) == 2818
    rows = run.bench.score(items, packet["answers"], packet["ended"])
    grades = dict(**run.bench.totals(rows), ended=sum(packet["ended"]))
    return packet, rows, grades


def verify(meta, rec, baseline):
    assert meta["seed"] == 0 and meta["dataset"] == "0.39.0" and meta["vocab"] == 8192
    assert {k:v for k,v in meta.items() if k != 'prepare_s'} == baseline
    assert meta["long_sequences"] > 0 and meta["counts"] == [2500]
    assert rec["inputs_sha"] == meta["inputs_sha"]
    assert rec["steps"] == sum(meta["counts"]) == sum(e["steps"] for e in rec["epochs"])
    assert [row["steps"] for row in rec["epochs"]] == meta["counts"] and len(meta['counts']) == 1
    assert rec["chat"]["steps"] == meta["chat_steps"]
    assert rec["text_tokens"] == sum(e["tokens"] for e in rec["epochs"]) == 37381884
    assert rec["chat"]["tokens"] == 417122 and meta["long_sequences"] == 9245
    assert meta["inputs_sha"] == "9df90c8b3950bfcaf7d5016f5b3a2168591f4d77844f522893ce69d63e00e55a"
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
    arms = run.ARMS
    for size in "sml":
        refs = {}
        for arm in arms:
            folder = path(size, arm)
            final = folder / "done.json"
            if partial and not final.exists():
                continue
            rec = read(final)
            packet, rows, graded = score(folder, items, prompts)
            assert graded == rec["score"]
            passed = graded["all"]["passed"]
            print(size, arm, passed, end=' ', flush=True)
            data = dict(passed=passed, ended=graded["ended"], text_s=rec["text_s"],
                        chat_s=rec["chat"]["seconds"], peak_gib=rec["peak_gib"])
            meta = read(folder / "input.json")
            if baseline is None:
                baseline = {k:v for k,v in meta.items() if k != 'prepare_s'}
                uniform = {k:rec[k] for k in ("gpu","torch","generation_batch","text_tokens")}
                uniform["chat_tokens"] = rec["chat"]["tokens"]
            verify(meta, rec, baseline)
            assert dict(chat_tokens=rec['chat']['tokens'],
                        **{k:rec[k] for k in ("gpu","torch","generation_batch","text_tokens")}) == uniform
            assert rec["name"] == folder.name
            data["gpu_tolerance"] = max(rec["cache"]["relative"]) < .001
            if (folder / "cpu.json").exists() or not partial:
                cpu = read(folder / "cpu.json")
                assert max(cpu["relative"]) < .001 and cpu["top1"] == cpu["tested"] == 12
                data["cpu"] = cpu
            transfer = read(folder / "transfer.json")
            data.update(params=rec["params"], rank=transfer["rank"]["all"]["source"]["accuracy"],
                        exact=transfer["exact"]["all"]["source"]["accuracy"], cache=rec["cache"],
                        decode_seconds=median(rec["decode"]))
            if "first_token_refined" in rec:
                selected = set(rec["first_token_refined"])
                assert all(0 <= i < len(rows) for i in selected)
                data["refined"] = len(selected)
                if "vg7" in refs:
                    missed = {i for i,r in enumerate(refs["vg7"]) if not r["passed"]}
                    data["refined_on_control_miss"] = len(selected & missed)
                    data["control_misses"] = len(missed)
            if arm == "vg7":
                data["difference"] = 0
            elif "vg7" in refs:
                n = records["vg7"][size]["params"]
                assert data["params"] == n
                data.update(differences(refs["vg7"], rows))
                assert data["difference"] == passed - records["vg7"][size]["passed"]
            print(data.get("difference","control pending"))
            refs[arm] = rows
            records.setdefault(arm, {})[size] = data
    if partial:
        return
    rates = timing()
    summary = {}
    for arm in arms:
        sample = list(records[arm].values())
        assert len(sample) == 3
        summary[arm] = dict(mean=mean(x["passed"] for x in sample), delta=mean(x["difference"] for x in sample),
                            rank=mean(x["rank"] for x in sample), exact=mean(x["exact"] for x in sample),
                            speed_pct=100*mean(rates[arm][size]/rates["vg7"][size]-1 for size in "sml"))
        print(arm, summary[arm])
    probes = [x for sizes in records.values() for x in sizes.values()]
    print("GPU <0.001", sum(x['gpu_tolerance'] for x in probes), "/", len(probes),
          "top1", sum(x['cache']['top1'] for x in probes), "max", max(max(x['cache']['relative']) for x in probes))
    print("CPU max", max(max(x['cpu']['relative']) for x in probes))
    selected = max(run.ARMS, key=lambda a:summary[a]['mean'])
    print("Selected training arm", selected)
    run.dump(run.HERE / "screen-comparison.json", dict(summary=summary, sizes=records, selected=selected,
             uniform=uniform, inputs_sha=baseline['inputs_sha'], tokenizer=baseline['tokenizer']['tokenizer_sha256']))


if __name__ == "__main__":
    if "--timing" in sys.argv:
        timing()
    else:
        analyze("--partial" in sys.argv)
