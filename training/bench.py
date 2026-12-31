"""Ask a run's model the cases of bench/, as bench/run.py asks them.

    python -m training.bench <run>              # its final model
    python -m training.bench <run> --weights best
    python -m training.bench <run> --chat       # in the chat template, turns ended by <|end|>

The prompt, the first reply kept as the answer and the scoring are
bench/run.py's own functions (`graded_reply`: a `block` item's reply
whole, by the `block` rule; any other's first reply, by its phrases); only the transport differs: the model is
asked here, greedily, up to the end of the line (bench/run.py's
`LLM_DEFAULT_ARGS`: temperature 0, a stop at "\\n"), or, for a reply
that opens a fenced block, to its closing fence within 400 new tokens
(`nsm.chat.reply_of`), instead of through an OpenAI-compatible server. Written to
`runs/<run>/eval/d<version>/bench.jsonl`, and its totals to summary.json.
With `--chat` the cases are sent as messages in the chat template —
the turns the case writes, split as training splits a record
(`nsm.chat.messages_of_prompt`): a text and its question one user turn,
each «> …» a user turn and each «< …» an answer before it — generation
stops at `<|end|>` —
each row records whether the turn ended so — and the results go to
`bench_chat.jsonl` and `summary.json`'s `bench_chat` totals, beside the
record-format ones. Both commands also write book_cognition_v2 in the
weights' trained layout and transfer for chat-trained weights. Each
block has its own denominators.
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
BLOCK_NEW = 400          # new tokens for a reply that opens a fenced block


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
             "text": case["text"].strip(), "prompt": prompt,
             **({"block": expect} if isinstance(expect, dict) else {"expect": expect}), "reject": reject,
             **({"generalizes": case["generalizes"]} if "generalizes" in case else {})}
            for case in b.load_cases(lang) for question, prompt, expect, reject in b.checks(case)]


def score(asked: list[dict], answers: list[str], ended: list[bool] | None = None) -> list[dict]:
    b = runner()
    rows = []
    for n, (item, raw) in enumerate(zip(asked, answers)):
        answer, ok = b.graded_reply(raw, item["question"], item["prompt"], item.get("block", item.get("expect")),
                                    item["reject"])
        row = {"bench_version": b.VERSION, "text": item["text"],
               "id": item["id"], "skill": item["skill"], "lang": item["lang"],
               **({"generalizes": item["generalizes"]} if "generalizes" in item else {}),
               "question": item["question"], "answer": answer, "passed": ok}
        if ended is not None:
            row["ended"] = ended[n]
        rows.append(row)
    return rows


def chat_messages(item: dict) -> list[dict]:
    """A case as a chat: the turns its prompt writes, a user turn last."""
    from nsm.chat import messages_of_prompt
    return messages_of_prompt(item["prompt"])


def ask_all(answer) -> list[dict]:
    """Every question, answered by `answer(lang, question, prompt)`."""
    asked = items()
    return score(asked, [answer(i["lang"], i["question"], i["prompt"]) for i in asked])


def totals(rows: list[dict]) -> dict:
    def part(key: str) -> dict:
        total = Counter(r[key] for r in rows if key in r)
        good = Counter(r[key] for r in rows if r["passed"] and key in r)
        return {v: {"passed": good[v], "total": n} for v, n in sorted(total.items())}
    good = sum(r["passed"] for r in rows)
    versions = {r.get("bench_version") for r in rows}
    if len(versions) > 1:
        raise ValueError("Cannot combine different benchmark versions")
    version = versions.pop() if versions else None
    return {**({"bench_version": version} if version else {}),
            "all": {"passed": good, "total": len(rows), "rate": good / len(rows) if rows else None},
            "by_lang": part("lang"), "by_skill": part("skill"),
            **({"by_generalizes": part("generalizes")} if any("generalizes" in r for r in rows) else {})}


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8",
                    newline="\n")


def _greedy(model, encoded: list[list[int]], max_new: int, stops: list[int], pad: int,
            batch: int) -> list[tuple[list[int], int | None]]:
    """Greedy continuations of token prompts: each one's new tokens up to
    the first of `stops`, and that stop, or None where `max_new` ran out."""
    import torch
    out = []
    model.eval()
    for start in range(0, len(encoded), batch):
        part = encoded[start:start + batch]
        width = max(map(len, part))
        ids = torch.full((len(part), width), pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, seq in enumerate(part):
            ids[row, width - len(seq):] = torch.tensor(seq)
            mask[row, width - len(seq):] = 1
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            made = model.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(), max_new_tokens=max_new,
                                  do_sample=False, eos_token_id=stops if len(stops) > 1 else stops[0],
                                  pad_token_id=pad)
        for row in made[:, width:].cpu().tolist():
            stop = next((k for k, t in enumerate(row) if t in stops), None)
            out.append((row, None) if stop is None else (row[:stop], row[stop]))
    return out


def _replies(model, tok, encoded: list[list[int]], max_new: int, stops: list[int], pad: int,
             batch: int) -> list[tuple[str, int | None]]:
    """Greedy replies cut where their answer ends (`nsm.chat.reply_of`): a
    line, or a fenced block through its closing fence. A reply that opens a
    block and ran out of `max_new` tokens before closing it is asked again
    with BLOCK_NEW; it is the same reply as far as it went, greedy."""
    from nsm.chat import opens_block, reply_of
    made = [(tok.decode(row, skip_special_tokens=True), stop)
            for row, stop in _greedy(model, encoded, max_new, stops, pad, batch)]
    longer = [k for k, (text, stop) in enumerate(made)       # a block still open where the tokens ran out
              if stop is None and opens_block(text.split("\n")[0].lstrip(" ")) and reply_of(text) == text]
    if longer and max_new < BLOCK_NEW:
        again = _greedy(model, [encoded[k] for k in longer], BLOCK_NEW, stops, pad, batch)
        for k, (row, stop) in zip(longer, again):
            made[k] = (tok.decode(row, skip_special_tokens=True), stop)
    return [(reply_of(text), stop) for text, stop in made]


def generate(model, tok, eos: int, prompts: list[str], batch: int = 32) -> list[str]:
    """Greedy continuations, each cut at its first line break (the stop at a
    line break), or, for a reply that opens a fenced block, after its
    closing fence, within BLOCK_NEW new tokens."""
    encoded = [[eos] + tok.encode(p, add_special_tokens=False).ids for p in prompts]
    return [text for text, _ in _replies(model, tok, encoded, MAX_NEW, [eos], eos, batch)]


def generate_chat(model, tok, eos: int, end: int, prompts: list[str], batch: int = 32,
                  max_new: int = MAX_NEW) -> tuple[list[str], list[bool]]:
    """Greedy chat replies, each cut at `<|end|>` and at its first line
    break, or, for a reply that opens a fenced block, after its closing
    fence, within BLOCK_NEW new tokens; the second list says whether the
    reply's turn ended with `<|end|>` (the measure of §8)."""
    encoded = []
    for p in prompts:
        ids = tok.encode(p, add_special_tokens=False)
        encoded.append([eos] + (ids if isinstance(ids, list) else ids.ids))
    replies = _replies(model, tok, encoded, max_new, [eos, end], eos, batch)
    return [text for text, _ in replies], [stop == end for _, stop in replies]


def ask_chat(model, tok, eos: int, info: dict, summary: dict, out: Path, weights: str = "final") -> dict:
    """The cases in the chat template: rows to `bench_chat[_best].jsonl` in `out`, the totals
    into `summary` (written by the caller) and returned. `training.train --bench` calls it
    on the model it has just trained."""
    from training import data
    from training.chat import trained_layout
    from training.common import END
    end = tok.token_to_id(END)
    if end is None:
        raise SystemExit(f"{info['tokenizer']['name']} has no chat template tokens to bench in")
    if trained_layout(info, weights) != "chat":
        print(f"note: {info['id']} ({weights}) was not trained in the chat template; "
              f"its chat bench is a baseline, not its skill")
    suffix = "" if weights == "final" else f"_{weights}"
    asked = items()
    prompts = [data.chat_prompt(chat_messages(i)) for i in asked]
    answers, ended = generate_chat(model, tok, eos, end, prompts)
    rows = score(asked, answers, ended)
    write(out / f"bench_chat{suffix}.jsonl", rows)
    handed = summary[f"bench_chat{suffix}"] = {**totals(rows), "ended": sum(ended), "version": runner().VERSION}
    print(f"{info['id']} ({weights}, chat): {handed['all']['passed']}/{handed['all']['total']}, "
          f"turns ended {handed['ended']}/{len(rows)}",
          {k: f"{v['passed']}/{v['total']}" for k, v in handed["by_lang"].items()}, flush=True)
    return handed


def main() -> None:
    from training.model import load_model
    from training import book_bench, data, tokenizer, transfer_bench

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run")
    ap.add_argument("--weights", default="final", choices=("final", "best"))
    ap.add_argument("--chat", action="store_true", help="ask in the chat template, not the record format")
    a = ap.parse_args()
    info = read_json(RUNS / a.run / "run.json")
    version = info["dataset"]["version"]
    tok = tokenizer.load(info["tokenizer"]["name"])
    eos = data.eos_id(tok)
    model = load_model(CHECKPOINTS / a.run / a.weights).cuda()
    print(f"Benchmark v{runner().VERSION}")
    out = RUNS / a.run / "eval" / f"d{version}"
    suffix = "" if a.weights == "final" else f"_{a.weights}"
    summary_path = out / "summary.json"
    summary = read_json(summary_path)
    if a.chat:
        ask_chat(model, tok, eos, {"id": a.run, **info}, summary, out, a.weights)
    else:
        asked = items()
        rows = score(asked, generate(model, tok, eos, [i["prompt"] for i in asked]))
        write(out / f"bench{suffix}.jsonl", rows)
        t = summary[f"bench{suffix}"] = totals(rows)
        print(f"{a.run} ({a.weights}): {t['all']['passed']}/{t['all']['total']}",
              {k: f"{v['passed']}/{v['total']}" for k, v in t["by_lang"].items()})
    book_bench.add_to_summary(summary, model, tok, info, out, a.weights)
    transfer_bench.add_to_summary(summary, model, tok, info, out, a.weights)
    write_json(summary_path, summary)


if __name__ == "__main__":
    main()
