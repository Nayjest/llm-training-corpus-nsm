"""Independently replay every final export on the newly released 2.0.0 chat benchmark."""
import argparse
import hashlib
import importlib.util
import io
from pathlib import Path
import subprocess
from collections import Counter
import tarfile
import time

from training import common, bench
from experiments.decoder033.audit import check, digest, dump, TOKENIZER, SIZES
from .report import ARMS, BASE, HERE, RESULTS, previous, table, decision

REV = "3b18ff04c6b1a0c9b820a8f496057fd6a462a9b4"
V2 = HERE/"benchmark2"
VERSION = "2.0.0"
TOK = common.TOKENIZERS/"bpe8k-de-en-es-fr-pl-uk-d0.33.0-chat-digits/tokenizer.json"


def suite():
    root = common.CHECKPOINTS/f"inventory-{REV}"
    archive = subprocess.check_output(["git","archive",REV,"bench/run.py","bench/cases",
                                       "bench/versions.json","training/bench.py"], cwd=common.REPO)
    with tarfile.open(fileobj=io.BytesIO(archive)) as f:
        f.extractall(root, filter="data")
    spec = importlib.util.spec_from_file_location("benchmark2",root/"training/bench.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.REPO = root
    control = common.read_json(root/"bench/versions.json")[VERSION]
    items = mod.items()
    source = (root/"bench/run.py").read_text(encoding="utf-8")
    rules = "".join(source[source.index(start):source.index(end)] for start,end in [
        ("WORD =", "def load_cases"), ("@lru_cache", "def marked"),
        ("def flat", "def check("), ("def answer_text", "def ask(")])
    check(hashlib.sha256(rules.encode()).hexdigest()==control["grader_sha256"],"v2 grader")
    check(mod.runner().VERSION==VERSION and len(items)==977 and digest(items)==control["items_sha256"], "v2 cases")
    return mod,items,control


def predict(folder, mod, items, arm):
    import torch
    from tokenizers import Tokenizer
    from training import data,model
    tok = Tokenizer.from_file(str(TOK))
    eos,end = data.eos_id(tok),tok.token_to_id(common.END)
    net = model.load_model(folder,local_files_only=True).float().cpu().eval()
    check(net.config.study_arm==("base" if arm==BASE else arm) and net.config.ffn_activation=="gelu","arm")
    prompts=[data.chat_prompt(mod.chat_messages(i)) for i in items]
    answers,ended=[],[]
    # Same contiguous batches, greedy decoding and first-line stop as training.bench.generate_chat.
    with torch.inference_mode():
        for start in range(0,len(prompts),32):
            rows=[[eos]+tok.encode(p,add_special_tokens=False).ids for p in prompts[start:start+32]]
            width=max(map(len,rows))
            ids=torch.full((len(rows),width),eos,dtype=torch.long)
            mask=torch.zeros_like(ids)
            for i,seq in enumerate(rows):
                ids[i,width-len(seq):]=torch.tensor(seq)
                mask[i,width-len(seq):]=1
            made=net.generate(input_ids=ids,attention_mask=mask,max_new_tokens=mod.MAX_NEW,
                              do_sample=False,eos_token_id=[eos,end],pad_token_id=eos)
            for row in made[:,width:].tolist():
                stop=next((k for k,t in enumerate(row) if t in (eos,end)),len(row))
                answers.append(tok.decode(row[:stop],skip_special_tokens=True).split("\n")[0])
                ended.append(stop<len(row) and row[stop]==end)
    return dict(answers=answers,ended=ended,prompts=digest(prompts),torch=str(torch.__version__))


def replay(controls):
    import torch
    torch.set_num_threads(4)
    mod,items,control=suite()
    print("verified",VERSION,control["items_sha256"][:12],flush=True)
    for arm in (BASE,*ARMS):
        for size in SIZES:
            dst=V2/size/(arm+".json")
            if dst.exists():
                continue
            path=(previous.RESULTS if arm==BASE else RESULTS)/size/arm/"run.json"
            if not path.exists():
                continue
            run=common.read_json(path)
            weights=(controls if arm==BASE else common.REPO)/"training/checkpoints"/run["run"]/"final"
            check(common.sha256(weights/"model.safetensors")==run["weights_sha256"],"weight hash")
            check(common.sha256(TOK)==TOKENIZER,"tokenizer hash")
            start=time.monotonic()
            print("evaluating",size,arm,flush=True)
            out=predict(weights,mod,items,arm)
            scored=mod.totals(mod.score(items,out["answers"],out["ended"]))
            out.update(suite=control,weight_hash=run["weights_sha256"],device="cpu-fp32",scores=scored)
            dump(dst,out)
            print(size,arm,scored["all"]["passed"],round(time.monotonic()-start,1),"s",flush=True)


def audit(partial=False):
    mod,items,control=suite()
    runs={}
    checks=set()
    for arm in (BASE,*ARMS):
        for size in SIZES:
            path=V2/size/(arm+".json")
            if not path.exists() and partial:
                continue
            r=common.read_json(path)
            ref=common.read_json((previous.RESULTS if arm==BASE else RESULTS)/size/arm/"run.json")
            check(r["suite"]==control and r["weight_hash"]==ref["weights_sha256"], "v2 source")
            check(len(r["answers"])==len(r["ended"])==len(items),"answer count")
            checks.add((r["device"],r["torch"],r["prompts"]))
            scored=mod.totals(mod.score(items,r["answers"],r["ended"]))
            check(scored==r["scores"],"v2 score")
            runs[size,arm]={"correct":scored["all"]["passed"]}
    check(len(checks)==1,"one environment")
    return runs


def section():
    mod,items,control=suite()
    baseline=Counter(i["prompt"] for i in bench.items())
    shared=sum((baseline & Counter(i["prompt"] for i in items)).values())
    verified=audit()
    return ["## General chat on benchmark 2.0.0", "",
            "This version was released after training began. We evaluated each final",
            "model again on CPU in FP32, including the three vg2 controls. Of 977",
            f"prompts, {shared} matched the previous inventory, counting duplicates.",
            "Both prompts and grading changed. The new comparison is a separate",
            "check and does not change the original selection rule.", "",
            table(verified,"correct",977), "",
            f"Highest mean on 2.0.0 — {decision(verified)}. See the [complete replies](benchmark2)."]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--controls",type=Path)
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    if args.controls:
        replay(args.controls)
    if all((V2/s/(BASE+".json")).exists() for s in SIZES):
        data=audit(args.partial)
        print(table(data,"correct",977))
        print("Top v2 mean",decision(data))
