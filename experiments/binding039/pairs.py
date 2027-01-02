"""Did an isolated change in mass or rule move predictions in the right direction?"""
from collections import defaultdict
import gzip
import json
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE/"results"


def paired(path):
    groups = defaultdict(list)
    with gzip.open(path, 'rt', encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            axes = ["event", "law"] if r["task"] == "application" else ["event" if r["task"] == "role" else "law"]
            for axis in axes:
                constant = "event" if axis == "law" else "law"
                key = (r["task"], axis, r["site"], r["lang"], r[constant])
                groups[key].append(r)
    totals = defaultdict(lambda: dict(n=0, both=0, wrong=0, same=0, ties=0, ordered=0, flat=0))
    for (task, axis, *_), pair in groups.items():
        a,b = sorted(pair, key=lambda x:x["answer"])
        assert (a["answer"],b["answer"]) in (("A.","B."),("1.","2."))
        assert a[axis] != b[axis]
        t = totals[task+"_"+axis]
        t["n"] += 1
        left,right = a["calibrated"], b["calibrated"]
        if not left or not right:
            t["ties"] += 1
        elif left == right:
            t["same"] += 1
        elif left == a["answer"]:
            t["both"] += 1
        else:
            t["wrong"] += 1
        # Bias from any fixed choice prior cancels. No label-guided change to model scores.
        def margin(row):
            x,y = row["logp"]
            return x-y
        t["ordered"] += int(margin(a) > margin(b))
        t["flat"] += int(margin(a) == margin(b))
    assert len(totals)==4 and all(x["n"] == 1536 for x in totals.values())
    return dict(totals)


def main():
    report = {}
    for size in "sml":
        for arm in ("vg9","wide","reread"):
            folder = RESULTS / (size+"-"+arm)
            path = RESULTS/"speed"/(size+"-steps.jsonl.gz") if arm=="vg9" else folder/"steps.jsonl.gz"
            if path.exists() and (path.parent/"done.json").is_file():
                report[size+"-"+arm] = paired(path)
                print(size,arm,report[size+"-"+arm]["role_event"])
    (HERE/"pairs.json").write_text(json.dumps(report,indent=2)+"\n", encoding="utf8")


if __name__=="__main__":
    main()
