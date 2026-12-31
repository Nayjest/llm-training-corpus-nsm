"""Re-grade the saved answers, verify paired inputs and generate the decision table."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

from training import bench
from experiments.final035 import scoring

HERE = Path(__file__).parent
FOCUS = ['count','unknown', 'belief', 'logic', 'access']


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def collect(root):
    controls = set()
    seen = set()
    checkpoints = {}
    timings = {}
    items = scoring._cases()[0]
    for path in sorted(root.glob('*/*/done.json')):
        folder = path.parent
        data = load(folder/'input.json')
        info = load(path)
        key = info["name"]
        size, arm = key.split('-')
        assert key not in seen and size in 'sml' and arm in ('base','wide','mild','relu2')
        seen.add(key)
        assert info["inputs_sha"] == data['inputs_sha']
        assert data["seed"] == 0 and data["dataset"] == "0.35.0"
        assert sum(data["counts"]) == info['steps'] and len(info['epochs']) == 10
        assert info['text_tokens'] == sum(r['tokens'] for r in info['epochs'])
        assert set(info["scores"]) == ({"stock","ema","lr","compiled"} if arm=='base' else {"stock","ema"})
        assert info['backend'] == ('triton' if arm!='relu2' else None)
        timings[key] = info
        for label, count in info["scores"].items():
            slot = folder / label
            score = scoring.verify(slot)
            assert load(slot/'summary.json')["score"] == score
            assert score['passed'] == count and score['total'] == 2098
            chat = info['chat']['stock' if label=='ema' else label]
            assert data['chat_steps'] == chat['steps']
            controls.add((data['tokenizer']['tokenizer_sha256'], data['inputs_sha'], tuple(data['counts']),
                          info["text_tokens"], chat['tokens'], score['prompts_sha256'], data['chat_steps'],
                          data["chat_lr"], json.dumps(data['configs'],sort_keys=True)))
            with gzip.open(slot/scoring.REPLIES, 'rt', encoding='utf8') as f:
                packet=json.load(f)
            rows=bench.score(items, packet['answers'][:len(items)], packet['ended'][:len(items)])
            name = arm if label=='stock' else (arm+'-ema' if label=='ema' else label)
            transfer=load(slot/'transfer.json')
            checkpoints[name,size] = dict(score=score, totals=bench.totals(rows), transfer={
                mode: transfer[mode]['all'] for mode in ('exact','rank')},
                hits=[int(r['passed']) for r in rows], chat_s=chat['seconds'])
    assert len(controls)==1, f"found {len(controls)} input groups"
    assert len(seen)==12 and len(checkpoints)==30, (seen,len(checkpoints))
    return checkpoints, timings


def analyze(root):
    checkpoints,timings=collect(root)
    result={}
    for name in sorted({k for k,_ in checkpoints}):
        rows=[checkpoints[name,s] for s in "sml"]
        base=[checkpoints['base',s] for s in "sml"]
        diff=[[a-b for a,b in zip(r['hits'], b0['hits'], strict=True)] for r,b0 in zip(rows,base)]
        scores=[r['score']['passed'] for r in rows]
        result[name]=dict(scores=scores, mean=mean(scores), delta=mean(sum(d) for d in diff),
                          fixed=sum(d.count(1) for d in diff), broken=sum(d.count(-1) for d in diff),
                          ended=sum(r['score']['ended'] for r in rows),
                          chat_s=[round(r['chat_s'],2) for r in rows],
                          diagnostics={k:sum(r['score']['diagnostics'][k]['passed'] for r in rows)
                                       for k in rows[0]['score']['diagnostics']},
                          transfer={mode:{k:mean(r['transfer'][mode]['source'][k] for r in rows)
                                          for k in ['accuracy','event_both','law_both','all_four']}
                                    for mode in ('exact','rank')},
                          **{k:{lang:sum(r['totals'][k][lang]['passed'] for r in rows)
                                for lang in rows[0]['totals'][k]} for k in ('by_lang','by_skill','by_generalizes')
                             if k in rows[0]['totals']})
    for arm in ('base','wide','mild','relu2'):
        times=[timings[s+'-'+arm] for s in 'sml']
        result[arm].update(params=[r['params'] for r in times],gpu=[r['gpu'] for r in times],
                           text_s=[round(r['text_s'],2) for r in times],
                           steps_per_s=[round(sum(e['steps'] for e in r['epochs'][1:]) /
                                              sum(e['seconds'] for e in r['epochs'][1:]),2) for r in times])
    for name,r in sorted(result.items(),key=lambda x:-x[1]['mean']):
        print(f"{name:12s}",r['scores'],round(r['mean'],2),round(r['delta'],2),
              r['fixed'],r['broken'],r['ended'])
    return result


if __name__ == '__main__':
    summary = analyze(HERE/'results')
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf8')

