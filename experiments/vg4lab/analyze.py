"""Independently regrade the 15 saved answers and check matching training inputs."""
from pathlib import Path
import gzip
import json
from statistics import mean, median

from training import bench
from experiments.vg4lab import run

HERE = Path(__file__).parent
SIZES = "sml"
ARMS = ("base","ffn","canon","attnres","delta")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def throughput(path):
    data = read(path)
    measured = {arm: [] for arm in ARMS}
    for size in SIZES:
        rows = data["sizes"][size]
        assert len(rows) == 6 and rows[0]["arm"] == rows[-1]["arm"] == "base"
        assert set(r["arm"] for r in rows) == set(ARMS)
        for r in rows:
            assert len(r["seconds"]) == 3 and r["steps"] == 32
            assert r["tokens_s"] == 32 * 32 * 511 / median(r["seconds"])
        for arm in ARMS:
            measured[arm].append(mean(r["tokens_s"] for r in rows if r["arm"] == arm))
    return {arm:dict(tokens_s=list(map(round,rates)),
                     mean_change_pct=100*mean(x/y-1 for x,y in zip(rates,measured["base"],strict=True)))
            for arm,rates in measured.items()}


def verify_all(root):
    controls = set()
    seen = set()
    answers = {}
    timings = {}
    items, _ = run.cases()
    for fn in sorted(root.glob("*/*/done.json")):
        d=read(fn)
        p=fn.parent
        name=d['name']
        size,arm=name.split('-')
        assert name==p.name and name not in seen and size in SIZES and arm in ARMS
        seen.add(name)
        meta=read(p/'input.json')
        assert meta['dataset']=='0.36.0' and meta['seed']==0
        assert d['inputs_sha']==meta['inputs_sha']
        assert len(d['epochs'])==len(meta['counts'])==10
        assert d['steps']==sum(meta['counts'])==sum(e['steps'] for e in d['epochs'])
        assert d['text_tokens']==sum(e['tokens'] for e in d['epochs'])
        assert d['backend']=='triton'
        assert d['chat']['steps']==meta['chat_steps']
        score=run.verify(p)
        assert score==d['score']
        controls.add((meta['inputs_sha'],tuple(meta['counts']),meta['chat_steps'],meta['chat_lr'],
                      meta['tokenizer']['tokenizer_sha256'],run.digest(meta['configs']),d['text_tokens'],d['chat']['tokens']))
        with gzip.open(p/'answers.json.gz','rt',encoding='utf-8') as fp:
            raw=json.load(fp)
        answers[arm,size]=bench.score(items,raw['answers'],raw['ended'])
        d['transfer']=read(p/'transfer.json')
        timings[arm,size]=d
        print(name,score['all']['passed'],round(d['text_s']+d['chat']['seconds']),flush=True)
    assert len(controls)==1, controls
    assert len(seen)==15,seen
    print(controls)
    speed=throughput(HERE/'speed'/'gpu.json')
    result={}
    for arm in ARMS:
        models=[timings[arm,z] for z in SIZES]
        for z,r in zip(SIZES,models):
            assert .999*timings['base',z]['params'] <= r['params'] <= timings['base',z]['params']
        diff=[[int(x['passed'])-int(y['passed']) for x,y in zip(answers[arm,s],answers['base',s],strict=True)] for s in SIZES]
        scores=[d['score']['all']['passed'] for d in models]
        result[arm]=dict(throughput=speed[arm],scores=scores,mean=mean(scores),delta=mean(sum(k) for k in diff),
                         recovered=sum(k.count(1) for k in diff),lost=sum(k.count(-1) for k in diff),
                         params=[d['params'] for d in models],gpus=[d['gpu'] for d in models],
                         seconds=[round(d['text_s']+d['chat']['seconds'],1) for d in models],
                         ended=[d['score']['ended'] for d in models],
                         all_sizes_missed=sum(all(not x['passed'] for x in group) for group in
                                               zip(*(answers[arm,s] for s in SIZES),strict=True)),
                         transfer={mode:{k:mean(d['transfer'][mode]['all']['source'][k] for d in models)
                                              for k in ['accuracy','event_both','law_both','all_four']}
                                   for mode in ('exact','rank')},
                         **{k:{lang:sum(d['score'][k][lang]['passed'] for d in models)
                               for lang in models[0]['score'][k]} for k in ('by_lang','by_skill','by_generalizes')})
        print(arm, scores, result[arm]['mean'],result[arm]['delta'],result[arm]['seconds'])
    best = max(ARMS, key=lambda a: result[a]["mean"])
    print("Selected", best, result[best]["delta"])
    return result


if __name__=="__main__":
    res=verify_all(HERE/'results')
    (HERE/'summary.json').write_text(json.dumps(res,indent=2,ensure_ascii=False)+'\n','utf8')

