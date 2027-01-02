"""Check paired inputs and summarize synchronized timings, without a GPU."""
import json
from pathlib import Path
from statistics import median

HOME = Path(__file__).parent


def report():
    summary = {}
    inputs = set()
    for size in "sml":
        folder = HOME/"results"/size
        pairs = {}
        ref = json.loads((folder/"static-cold.json").read_text())
        for policy in ("static", "rows"):
            for phase in ("cold", "cached"):
                tag = policy+"-"+phase
                r = json.loads((folder/(tag+".json")).read_text())
                inputs.add(r["inputs"])
                assert r["batches"] == 18
                assert [p["targets"] for p in r["probes"]] == [15299, 14617, 15769]
                assert abs(r["median_ms"] - 1000*median(r["block_s"])/18) < 1e-10
                if phase == "cached":
                    assert r["fx"] == {"fxgraph_cache_hit": 2*r["graphs"]}
                assert (size, policy, phase) == (r["size"], r["policy"], r["phase"])
                assert r["gpu"] == ref["gpu"] and r["torch"] == ref["torch"]
                assert len(r["block_s"]) == 4 and [p["books"] for p in r["probes"]] == [4,3,5]
                assert [p["targets"] for p in r["probes"]] == [p["targets"] for p in ref["probes"]]
                loss_delta = max(abs(x["loss"] - y["loss"]) for x,y in zip(r["probes"],ref["probes"]))
                error = max(p.get("relative_l2",0) for p in r["probes"])
                first = r["decoder_s"] + r["probes"][0]["seconds"]
                three = r["decoder_s"] + sum(p["seconds"] for p in r["probes"])
                pairs[tag] = dict(first_s=round(first,3), first_three_s=round(three,3), graphs=r["graphs"],
                                  ms=round(r["median_ms"],3), max_loss_delta=loss_delta, max_relative_l2=error)
        pooled = {}
        for policy in ("static","rows"):
            blocks = [t for phase in ("cold","cached")
                      for t in json.loads((folder/f"{policy}-{phase}.json").read_text())["block_s"]]
            pooled[policy] = median(blocks)*1000/ref["batches"]
        ms = pooled["rows"] - pooled["static"]
        saved = pairs["static-cold"]["first_three_s"] - pairs["rows-cold"]["first_three_s"]
        summary[size] = dict(pairs=pairs, median_ms={k:round(v,3) for k,v in pooled.items()},
                       warm_throughput_pct=round(100*(pooled["static"]/pooled["rows"]-1),2),
                       cold_saved_s=round(saved,2), projected_saved_2500_s=round(saved - 2497*ms/1000,2),
                       break_even_steps=round(3 + 1000*saved/ms) if ms>0 and saved>0 else None)
        print(size, summary[size])
    assert inputs == {"72311c2da47e2355ca2e3930e5b689b4aeec26b249b3ebca0fae5a6c5196f3fd"}
    (HOME/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


def tails():
    sched = json.loads((HOME/"schedule.json").read_text())
    assert sched["epochs"] == 10 and sched["steps"] == 39942
    saved = [k for k,v in sched["compiled_shapes"].items() if v == 1]
    assert set(saved) == {"8x512", "12x512", "16x512"}
    results = {}
    for size in "sml":
        r = json.loads((HOME/"tails"/f"{size}.json").read_text())
        rows = r["probes"]
        assert size == r["size"] and [p["rows"] for p in rows] == [8, 12, 16]
        assert [p["eager"]["targets"] for p in rows] == [3736, 5031, 7148]
        for i,p in enumerate(rows,1):
            a, b = p["compiled"], p["eager"]
            assert a["targets"] == b["targets"] and a["graphs"] == i+1 and b["graphs"] == i
        old, new = (sum(p[k]["seconds"] for p in rows) for k in ("compiled", "eager"))
        results[size] = dict(compiled_s=old, eager_s=new, saved_s=old-new,
            max_relative_l2=max(p["relative_l2"] for p in rows),
            max_loss_delta=max(abs(p["compiled"]["loss"]-p["eager"]["loss"]) for p in rows))
        print(size, results[size])
    (HOME/"tails.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    report()
    tails()
