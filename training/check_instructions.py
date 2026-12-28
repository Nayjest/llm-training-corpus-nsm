"""Check the answer format and both orders of the same options on a finished model."""

import argparse
from collections import defaultdict
from pathlib import Path
import random
import unicodedata

from nsm.core.realize import Language
from training import common, data


def questions(languages, *, options=True):
    """Two questions and both option orders per scene, with unfamiliar wording."""
    rows = defaultdict(list)
    forms = Path(__file__).with_suffix(".tsv").read_text(encoding="utf-8")
    for line in forms.splitlines():
        lang, reads, sleeps, who_reads, who_sleeps, given, word, letter = line.split("\t")
        if lang not in languages:
            continue
        pool = list(dict.fromkeys(n["name"] for n in Language.load(lang).names))
        names = random.Random("read-sleep").sample(pool, 48)
        for i in range(24):
            pair = names[2*i:2*i+2]
            facts = [reads.format(name=pair[0]), sleeps.format(name=pair[1])]
            story = " ".join(facts[::-1] if i % 2 else facts)
            for target, question in enumerate((who_reads, who_sleeps)):
                person = pair[target]
                for kind, task in (("named", given.format(target=person)), ("fact", story + " " + question)):
                    if not options:
                        rows[kind + "_word"].append(((lang, i), f"{task}\n{word}", person))
                        continue
                    for form, suffix in (("word", word), ("letter", letter)):
                        for gold in "AB":
                            a, b = (person, pair[1-target]) if gold == "A" else (pair[1-target], person)
                            text = f"A. {a}\nB. {b}\n{task}\n{suffix}"
                            expected = person if form == "word" else gold + "."
                            rows[kind + "_" + form].append(((lang, i), text, expected))
    if {key[0] for key, _, _ in rows["named_word"]} != set(languages):
        raise ValueError(f"missing instruction checks for {languages}")
    return rows


def correct(expected, reply, ended):
    if not ended:
        return False
    if expected in ("A.", "B."):
        return reply == expected

    return normalize(reply) == normalize(expected)


def normalize(text):
    return unicodedata.normalize("NFC", text).strip().rstrip(".!?").strip().casefold()


def check(model, tok, rows):
    import torch

    eos, end = data.eos_id(tok), tok.token_to_id(common.END)
    batch, limit = 64, 10
    prompts = []
    for key, text, answer in rows:
        prompt = data.chat_prompt([dict(role="user", content=text)])
        ids = [eos] + tok.encode(prompt, add_special_tokens=False).ids
        prompts.append((ids, key, answer))
    prompts.sort(key=lambda row: len(row[0]))
    groups = defaultdict(list)
    replies = defaultdict(set)
    with torch.inference_mode():
        for start in range(0, len(prompts), batch):
            part = prompts[start:start + batch]
            width = len(part[-1][0])
            tokens = torch.full((len(part), width), eos, dtype=torch.long)
            mask = torch.zeros_like(tokens)
            for k, (ids, _, _) in enumerate(part):
                tokens[k, -len(ids):] = torch.tensor(ids)
                mask[k, -len(ids):] = 1
            out = model.generate(input_ids=tokens.to(model.device), attention_mask=mask.to(model.device),
                                 max_new_tokens=limit, do_sample=False, eos_token_id=[eos, end], pad_token_id=eos)
            for (_, key, answer), ids in zip(part, out[:, width:].tolist(), strict=True):
                stop = next((i for i, t in enumerate(ids) if t in (end, eos)), len(ids))
                reply = tok.decode(ids[:stop], skip_special_tokens=False)
                groups[key].append(correct(answer, reply, stop < len(ids) and ids[stop] == end))
                replies[key].add(normalize(reply))
    return dict(passed=sum(map(sum, groups.values())), total=len(rows),
                complete=sum(all(v) for v in groups.values()), scenes=len(groups),
                unchanged=sum(len(v) == 1 for v in replies.values()))


def main():
    import torch
    from tokenizers import Tokenizer
    from transformers import Qwen3ForCausalLM

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="local run id or path to a run directory")
    parser.add_argument("--no-options", action="store_true", help="ask for both names without listing options")
    args = parser.parse_args()
    run = (common.RUNS / args.run).resolve()
    info = common.read_json(run / "run.json")
    weights = run.parents[1] / "checkpoints" / run.name / "final"
    tok = Tokenizer.from_file(str(weights / "tokenizer.json"))
    model = Qwen3ForCausalLM.from_pretrained(weights, local_files_only=True)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    for task, rows in questions(info["dataset"]["languages"], options=not args.no_options).items():
        result = check(model, tok, rows)
        unit = "both" if args.no_options else "all four"
        print(f"{task}: {result['passed']}/{result['total']}, "
              f"{unit} {result['complete']}/{result['scenes']}, "
              f"unchanged {result['unchanged']}/{result['scenes']}", flush=True)


if __name__ == "__main__":
    main()
