"""A chat run's model asked in the chat template: its natural text and its skills.

    python -m training.skills_over_text.chat_eval <run> [<run> ...]
    python -m training.skills_over_text.chat_eval <run> --weights best    # before the chat phase

A run with a chat phase ends its answers with `<|end|>`, not with the
line break and `<|endoftext|>` of the record format, so the record-format
evaluations of its final model score most answers wrong (its `skills`:
0 of 94). This asks the model in the chat layout (`data.variant`), each
answer an assistant turn with its `<|end|>`, right when greedy decoding
writes all of it:

- natural text: the valid and probe records, summed as `evaluate.type_sums`
  and `evaluate.number_sums` sum them (bits of text and of answers,
  characters of text and of answers, answers, right), the template's own
  tokens left out of the bits as `evaluate.summarize` leaves them;
  written as `chat_types` and `chat_numbers`;
- skills: the held-out records of `data.SkillStream.tests`, 512 a skill,
  drawn by the skill's name alone; the tests of the recipe's stream, so a
  run without skills is asked the same records; written as `skills_chat`.

Into the run's summary.json; with `--weights best`, the keys end in `_best`.
"""

from __future__ import annotations

import argparse
import tomllib
from dataclasses import replace

from nsm.chat import messages_of, system_lines_for
from training import data, evaluate, tokenizer
from training.common import CHECKPOINTS, REPO, RUNS, read_json, write_json
from training.train import skill_stream

RECIPE = REPO / "training" / "configs" / "archive" / "skills-over-text" / "s-c-r128k-e30-words-gated.toml"


def add(found: dict, key: str, row: list) -> None:
    old = found.setdefault(key, [0.0, 0.0, 0, 0, 0, 0])
    found[key] = [a + b for a, b in zip(old, row)]


def natural(model, tok, eos: int, langs: list[str], context: int) -> tuple[dict, dict]:
    """Per split, the sums of each record type, and of the natural records
    by the numbers they hold with `<split>/number answers`, in the chat
    layout: `evaluate.type_sums` and `evaluate.number_sums` of that layout."""
    sets = {(lang, split): data.fitting(data.encode(tok, lang, split, data.types(lang)), context)
            for split in ("valid", "probe") for lang in langs}
    chat_sets, cats = evaluate.in_layout(sets, tok, "chat", context)
    _, scored_all = evaluate.evaluate(model, chat_sets, eos, cats, tok=tok, layout="chat")
    types: dict[str, list] = {}
    numbers: dict[str, list] = {}
    for (lang, split), recs in chat_sets.items():
        for rec, cat, (loss, ok, _) in zip(recs, cats[(lang, split)], scored_all[(lang, split)]):
            text_chars, answer_chars = data.char_counts(rec)
            right = [bool(ok[first:last].all()) for first, last, _ in rec.answers]
            row = [float(loss[cat == 0].sum()) / evaluate.LN2, float(loss[cat == 1].sum()) / evaluate.LN2,
                   text_chars, answer_chars, len(right), sum(right)]
            add(types, f"{split}/{rec.type}", row)
            if rec.type == evaluate.SYMBOLIC:
                continue
            add(numbers, f"{split}/{evaluate.number_group(rec)}", row)
            turns = [m["content"] for m in messages_of(rec.text, system_lines_for(lang)) or []
                     if m["role"] == "assistant"]
            for (first, last, _), good, said in zip(rec.answers, right, turns):
                if evaluate.says_number(said, lang):
                    add(numbers, f"{split}/number answers",
                        [0.0, float(loss[first:last].sum()) / evaluate.LN2, 0, len(said) + 1, 1, int(good)])
    rounded = lambda d: {k: [round(v[0], 2), round(v[1], 2), *v[2:]] for k, v in sorted(d.items())}  # noqa: E731
    return rounded(types), rounded(numbers)


def skills(model, tok, eos: int, cfg: dict, seed: int) -> dict:
    """`evaluate.skills` of the recipe's held-out records read in the chat layout."""
    stream = skill_stream(cfg, tok, eos, seed)
    context = cfg["model"]["context"]
    tests, fallback = {}, 0
    for kind, recs in stream.tests(int(cfg["skills"]["eval_records"])).items():
        made = []
        for rec in recs:
            ids, answers = data.variant(rec, tok, "chat")
            fallback += ids == rec.ids          # no answer to make a turn of: the record format
            if len(ids) + 1 <= context:
                made.append(replace(rec, ids=ids, starts=[], answers=answers, cache={}))
        tests[kind] = made
    found = evaluate.skills(model, tests, eos, stream.facts)
    return {**{k: found[k] for k in ("threshold", "passed", "total", "mean", "by_lang")}, "fallback": fallback,
            "accuracy": {k: v["accuracy"] for k, v in found["kinds"].items()}}


def main() -> None:
    from training.model import load_model

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--weights", default="final", choices=("final", "best"))
    ap.add_argument("--only", choices=("natural", "skills"), help="one of the two evaluations")
    a = ap.parse_args()
    cfg = tomllib.loads(RECIPE.read_text(encoding="utf-8"))
    end = "" if a.weights == "final" else f"_{a.weights}"
    for run in a.runs:
        info = read_json(RUNS / run / "run.json")
        tok = tokenizer.load(info["tokenizer"]["name"])
        eos = data.eos_id(tok)
        model = load_model(CHECKPOINTS / run / a.weights).cuda()
        path = RUNS / run / "eval" / f"d{info['dataset']['version']}" / "summary.json"
        summary = read_json(path)
        said = []
        if a.only != "skills":
            summary[f"chat_types{end}"], summary[f"chat_numbers{end}"] = natural(
                model, tok, eos, info["config"]["data"]["languages"], info["config"]["model"]["context"])
            said.append("natural text")
        if a.only != "natural":
            found = skills(model, tok, eos, cfg, info["seed"])
            summary[f"skills_chat{end}"] = found
            said.append(f"skills {found['passed']}/{found['total']}, mean {found['mean']:.3f}")
        write_json(path, summary)
        print(f"{run} ({a.weights}, chat): " + "; ".join(said), flush=True)
        del model


if __name__ == "__main__":
    main()
