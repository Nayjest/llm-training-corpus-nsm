"""Run from a v7 checkout with python <lab>/experiments/final035/shared.py."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
import subprocess

sys.path.insert(0,str(Path.cwd()))
from training import bench, data


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def compare(results):
    b = bench.runner()
    assert b.VERSION == "7.0.0"
    releases = json.loads((b.HERE/'versions.json').read_text(encoding="utf-8"))
    items = bench.items()
    assert digest(items)==releases['7.0.0']['items_sha256']
    # Preserve the order of common items and reject any change to a question or answer key.
    lab=Path(__file__).resolve().parents[2]
    old = json.loads(subprocess.check_output([sys.executable,"-c",
        "from training import bench;import json;print(json.dumps(bench.items()))"],cwd=lab))
    lookup = {digest(item):item for item in items}
    shared = [lookup[digest(i)] for i in old]
    assert len(shared)==2098 and digest(shared)==releases['6.0.0']['items_sha256']
    print("verified shared items",len(shared))
    prompts = [data.chat_prompt(bench.chat_messages(i)) for i in shared]
    checked = {}
    for path in sorted(results.glob('*/*/*/answers.json.gz')):
        with gzip.open(path, 'rt', encoding="utf-8") as f:
            p=json.load(f)
        assert p['prompts_sha256']==digest(prompts+[data.chat_prompt([dict(role='user',content=i['question'])])
                                                  for i in p['access']])
        rows=bench.score(shared,p['answers'][:len(shared)],p['ended'][:len(shared)])
        count=bench.totals(rows)['all']['passed']
        old=json.loads((path.parent/'summary.json').read_text())['score']['passed']
        checked[path.parent.parent.name+'-'+path.parent.name]=[old,count]
        if old!=count:
            print(path,old,count)
    print("regraded",len(checked),Counter(v-o for o,v in checked.values()))
    return checked


if __name__=="__main__":
    compare(Path(__file__).parent/'results')

