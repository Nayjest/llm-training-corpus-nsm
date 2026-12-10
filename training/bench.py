"""Ask a run's model the cases of bench/, as bench/run.py asks them.

    python -m training.bench <run>              # its final model
    python -m training.bench <run> --weights best

The prompt, the first line kept as the answer and the scoring are
bench/run.py's own functions; only the transport differs: the model is
asked here, greedily, up to the end of the line (bench/run.py's
`LLM_DEFAULT_ARGS`: temperature 0, a stop at "\\n"), instead of through an
OpenAI-compatible server. Written to
`runs/<run>/eval/d<version>/bench.jsonl`, and its totals to summary.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from functools import cache
from pathlib import Path

from training.common import CHECKPOINTS, REPO, RUNS, read_json, write_json

MAX_NEW = 200


@cache
def runner():
    """bench/run.py as a module."""
    spec = importlib.util.spec_from_file_location("bench_run", REPO / "bench" / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def items(lang: str | None = None) -> list[dict]:
    b = runner()
    return [{"id": b.name(case), "skill": case["skill"], "lang": case["lang"], "question": question,
             "prompt": prompt, "expect": expect, "reject": reject}
            for case in b.load_cases(lang) for question, prompt, expect, reject in b.checks(case)]


def score(asked: list[dict], answers: list[str]) -> list[dict]:
    b = runner()
    rows = []
    for item, raw in zip(asked, answers):
        answer = b.first_line(raw)
        rows.append({"id": item["id"], "skill": item["skill"], "lang": item["lang"],
                     "question": item["question"], "answer": answer,
                     "passed": b.passed(answer, item["expect"], item["reject"])})
    return rows


def ask_all(answer) -> list[dict]:
    """Every question, answered by `answer(lang, question, prompt)`."""
    asked = items()
    return score(asked, [answer(i["lang"], i["question"], i["prompt"]) for i in asked])


def totals(rows: list[dict]) -> dict:
    def part(key: str) -> dict:
        total = Counter(r[key] for r in rows)
        good = Counter(r[key] for r in rows if r["passed"])
        return {v: {"passed": good[v], "total": n} for v, n in sorted(total.items())}
    good = sum(r["passed"] for r in rows)
    return {"all": {"passed": good, "total": len(rows), "rate": good / len(rows) if rows else None},
            "by_lang": part("lang"), "by_skill": part("skill")}


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8",
                    newline="\n")


def generate(model, tok, eos: int, prompts: list[str], batch: int = 32) -> list[str]:
    """Greedy continuations, each cut at its first line break."""
    import torch
    newline = "\n"
    out = []
    model.eval()
    for start in range(0, len(prompts), batch):
        encoded = [[eos] + tok.encode(p, add_special_tokens=False).ids for p in prompts[start:start + batch]]
        width = max(map(len, encoded))
        ids = torch.full((len(encoded), width), eos, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, seq in enumerate(encoded):
            ids[row, width - len(seq):] = torch.tensor(seq)
            mask[row, width - len(seq):] = 1
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            made = model.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(), max_new_tokens=MAX_NEW,
                                  do_sample=False, eos_token_id=eos, pad_token_id=eos)
        for row in made[:, width:].cpu().tolist():
            if eos in row:
                row = row[:row.index(eos)]
            out.append(tok.decode(row, skip_special_tokens=True).split(newline)[0])   # the stop at a line break
    return out


def main() -> None:
    from transformers import Qwen3ForCausalLM
    from training import data, tokenizer

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run")
    ap.add_argument("--weights", default="final", choices=("final", "best"))
    a = ap.parse_args()
    info = read_json(RUNS / a.run / "run.json")
    version = info["dataset"]["version"]
    tok = tokenizer.load(info["tokenizer"]["name"])
    eos = data.eos_id(tok)
    model = Qwen3ForCausalLM.from_pretrained(CHECKPOINTS / a.run / a.weights).cuda()
    asked = items()
    rows = score(asked, generate(model, tok, eos, [i["prompt"] for i in asked]))
    out = RUNS / a.run / "eval" / f"d{version}"
    suffix = "" if a.weights == "final" else f"_{a.weights}"
    write(out / f"bench{suffix}.jsonl", rows)
    summary_path = out / "summary.json"
    summary = read_json(summary_path)
    summary[f"bench{suffix}"] = totals(rows)
    write_json(summary_path, summary)
    t = totals(rows)
    print(f"{a.run} ({a.weights}): {t['all']['passed']}/{t['all']['total']}",
          {k: f"{v['passed']}/{v['total']}" for k, v in t["by_lang"].items()})


if __name__ == "__main__":
    main()
