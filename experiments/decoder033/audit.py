"""Audit one seed on S, M and L using the same two held-out suites as the 0.33.0 release."""
import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from statistics import mean

from training import bench, book_bench, book_cases, common
from .full import CHAT, CONCEPTS, PROMPTS, TOKENIZER, digest

HERE = Path(__file__).parent
RESULTS = HERE / "results"
WEIGHTS = ("vg1", "vg2")
SIZES = "sml"
SOURCES = {"vg1": "8f1e7e1bf35093e6300dc0127ce741c28f23220c",
           "vg2": "a0964e6512fbe7ac082bfd3643e6173305dbcd21"}
BOOKS = "dd76c737538d4cf4c482799e943f0fbec37312d4a38b878d8a8cafe110c48dbf"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False, indent=1) + "\n"
    if path.exists():
        check(path.read_text(encoding="utf-8") == data, f"changed archive: {path}")
    else:
        path.write_text(data, encoding="utf-8", newline="\n")


def collect(repo, size, arm, *, results=RESULTS, source=None, study=None):
    """Keep predictions and recipe evidence only. Never copy weights or account metadata."""
    decoder = "vg2" if study else arm
    tag = study+"x033" if study else ("full033" if arm == "vg1" else "geglu033")
    path, = (repo/"training/runs").glob(f"*_qwen3-{size}-c-e10-*-{decoder}-{tag}_d0.33.0_s0")
    run = common.read_json(path/"run.json")
    out = path/"eval/d0.33.0"
    scores = (repo/"comparison/cuda"/path.name) if arm == "vg1" else out
    result = common.read_json(scores/"scores.json")
    model = repo/"training/checkpoints"/path.name/"final"
    control = arm == "vg1"
    if study:
        check(common.read_json(model/"config.json")["study_arm"] == arm == study, "study variant")
        check(run["config"]["tag"] == tag, "study tag")
    check(common.read_json(model/"config.json").get("ffn_activation", "silu") ==
          ("silu" if control else "gelu"), "activation")
    check(common.sha256(model/"model.safetensors") == result["weights_sha256"], "checkpoint")
    check(result["run"] == run["id"] == path.name and run["status"] == "done", "status")
    check(run["git"]["commit"] == (source or SOURCES[arm]) and not run["git"]["dirty"], "launch revision")
    check(result["tokenizer_sha256"] == run["tokenizer"]["tokenizer_sha256"] == TOKENIZER, "tokenizer")
    check((result["bench_sha256"], result["prompts_sha256"], result["access_sha256"]) ==
          (CHAT, PROMPTS, CONCEPTS), "benchmark")
    check(run["text_backend"] == "inductor" and run["dataset"]["version"] == "0.33.0", "recipe")
    check(run["seed"] == 0 and not run["smoke"], "seed")
    check(run["config"]["model"]["arch_version"] == int(decoder[-1]), "decoder")
    check(run["steps"] == 29784 and run["chat_steps"] == 1489 and run["tokens"] == 434965908,
          "training budget")
    chat = common.read_jsonl(scores/"chat.jsonl")
    access = common.read_jsonl(scores/"access.jsonl")
    check(bench.totals(chat) == result["chat"], "chat result")
    check(sum(x["passed"] for x in access) == (result["access"]["all"]["correct"]
                                                 if control else result["access"]), "concept score")
    info = common.read_json(out/"summary.json")["book_cognition_v2"]
    check(info["suite_sha256"] == BOOKS and info["weights"] == "final", "book test")
    with gzip.open(out/"book_cognition_v2.jsonl.gz","rt",encoding="utf-8") as f:
        books = [json.loads(row) for row in f]
    check(book_bench.totals(books) == info["all"], "book totals")
    steps = common.read_jsonl(path/"metrics.jsonl")
    inputs = [[r["step"], r["tokens"], r["lr"], r.get("phase")] for r in steps if r["kind"] == "train"]
    check(len(inputs) == 1565 and inputs[-1][0] == 31273 and inputs[-1][1] == run["tokens"], "training log")
    config = run["config"]
    config.pop("name")
    config.pop("tag")
    config["model"].pop("arch_version")
    data = run["dataset"]
    check(len(data["access_rotation"]) == 6 and data["books"]["full_passes"] >= 1, "coverage")
    checked = dict(arm=arm, size=size, run=path.name, release=data["version"], commit=run["git"]["commit"],
                   seed=run["seed"], steps=run["steps"], chat_steps=run["chat_steps"], targets=run["tokens"],
                   activation="silu" if control else "gelu", parameters=run["parameters"]["total"],
                   gpu=run["environment"]["gpu"], torch=run["environment"]["torch"],
                   transformers=run["environment"]["transformers"], train_seconds=run["train_seconds"],
                   targets_per_second=run["tokens_per_second"], config=config, dataset_hash=digest(data),
                   input_files=digest(data["sha256"]), rotation=digest(data["access_rotation"]),
                   books=digest(data["books"]), training_log=digest(inputs),
                   weights_sha256=result["weights_sha256"], tokenizer=TOKENIZER, prompts=PROMPTS,
                   correct=result["chat"]["all"]["passed"], concepts=sum(x["passed"] for x in access),
                   book_scores=info["all"], chat_valid=run["result"]["chat"]["valid"]["accuracy"],
                   chat_probe=run["result"]["chat"]["probe"]["accuracy"])
    folder = results/size/arm
    dump(folder/"answers.json", dict(chat=[[x["answer"], x["ended"]] for x in chat],
                                     concepts=[[x["answer"], x["ended"]] for x in access],
                                     books=[[x[k] for k in ("lang", "case_id", "gold", "reply", "ended")]
                                            for x in books]))
    dump(folder/"run.json", checked)
    print(size, arm, checked["correct"], checked["concepts"], checked["gpu"], flush=True)


def read(size, arm, items, access, cases, *, results=RESULTS, source=None):
    folder = results/size/arm
    r = common.read_json(folder/"run.json")
    a = common.read_json(folder/"answers.json")
    check((r["size"], r["arm"], r["commit"]) == (size, arm, source or SOURCES[arm]), "identity")
    check(r["tokenizer"] == TOKENIZER and r["prompts"] == PROMPTS, "hashes")
    check(len(a["chat"]) == len(items) == 977 and len(a["concepts"]) == len(access) == 882, "items")
    answers, ended = zip(*a["chat"])
    chat = bench.score(items, answers, ended)
    r["chat"] = bench.totals(chat)
    check(r["chat"]["all"]["passed"] == r["correct"], "chat check")
    r["passed"] = {i for i, row in enumerate(chat) if row["passed"]}
    r["concept_hits"] = {i for i, ((answer, _), row) in enumerate(zip(a["concepts"], access, strict=True))
                         if answer.strip() == row["gold"]}
    check(len(r["concept_hits"]) == r["concepts"], "concept check")
    suite = {(i.lang, i.case_id, g): i for i in cases for g in "AB"}
    replies = [book_bench.response(suite.pop((lang, idx, gold)), gold, reply, end)
               for lang, idx, gold, reply, end in a["books"]]
    check(not suite and len(replies) == 540 and book_bench.totals(replies) == r["book_scores"], "books")
    return r


def audit(partial=False):
    items = bench.items()
    access = common.read_json(HERE/"access.json")
    _, cases = book_cases.load()
    check(digest(items) == CHAT and digest(access) == CONCEPTS
          and digest([asdict(x) for x in cases]) == BOOKS, "benchmark version")
    runs = {}
    for size, base, concepts in zip(SIZES, [354,395,426], [161,186,233], strict=True):
        first = runs[size,"vg1"] = read(size,"vg1",items,access,cases)
        check((first["correct"],first["concepts"]) == (base, concepts), "control scores")
        if partial and not (RESULTS/size/"vg2"/"run.json").exists():
            continue
        second = runs[size,"vg2"] = read(size,"vg2",items,access,cases)
        for key in ("seed","release","steps","chat_steps","targets","parameters","config","dataset_hash",
                    "input_files","rotation","books","training_log","tokenizer","prompts","torch","transformers"):
            check(first[key] == second[key], f"{size}: {key} mismatch")
        print(size, "chat", base, second["correct"], "concepts", concepts, second["concepts"])
    return runs


def decision(runs):
    check(len(runs) == 6, "still waiting for S, M or L")
    scores = {a: mean(runs[s,a]["correct"] for s in SIZES) for a in WEIGHTS}
    return "vg2" if scores["vg2"] > scores["vg1"] else "vg1"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", type=Path, help="worktree with the named run(s)")
    p.add_argument("--arm", choices=WEIGHTS)
    p.add_argument("--sizes", default=SIZES)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    if args.collect:
        for s in args.sizes:
            collect(args.collect, s, args.arm)
    verified = audit(args.partial)
    if len(verified) == 6:
        print("Decision:", decision(verified))
