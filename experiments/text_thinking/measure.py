"""Step 1: how often a trained model answers a text question right at
once, by the number of steps the question needs.

    python -m experiments.text_thinking.measure <checkpoint folder> --out results/base_s0.json

Each question is asked as the corpus asks it: the record's text, the
questions and right answers before it, then «> question» and «<». The
model writes greedily to the end of the line; the answer is right when
it is the record's own answer, character for character. The records are
fresh (`data.fresh`, salt "measure"), so the model has read none of them.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from nsm.core.words import Language
from experiments.text_thinking.data import fresh
from experiments.text_thinking.hops import FAMILIES, steps

LANGS = ("en", "es", "pl", "uk")
COUNT = 40                         # records of each kind


def questions(lang, salt: str = "measure", count: int = COUNT):
    """(family, kind, steps, prompt, answer) of every chain question."""
    out = []
    for fam in FAMILIES:
        for r, text in fresh(fam, salt, count, lang):
            lines = text.split("\n")
            first = next(i for i, l in enumerate(lines) if l.startswith("> "))
            for k, q in enumerate(r.questions):
                n = steps(fam, r, q)
                if n is None:
                    continue
                i = first + 2 * k
                prompt = "\n".join(lines[:i + 1]) + "\n<"
                out.append((fam, r.kind, n, prompt, lines[i + 1][2:]))
    return out


def load(path: str):
    from transformers import PreTrainedTokenizerFast
    import torch
    from training.ask import Model
    from training.common import EOS
    from training.model import load_model
    tok = PreTrainedTokenizerFast.from_pretrained(path)
    model = load_model(path).to("cuda").eval()
    return Model(model, tok, tok.convert_tokens_to_ids(EOS), "cuda")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=COUNT)
    args = ap.parse_args()
    m = load(args.weights)
    rows, start = [], time.time()
    for code in LANGS:
        lang = Language.load(code)
        for fam, kind, n, prompt, gold in questions(lang, count=args.count):
            said = m.generate(prompt, stop="\n", max_new=40).strip()
            rows.append({"lang": code, "family": fam, "kind": kind, "steps": n,
                         "gold": gold, "said": said, "right": said == gold})
    table = defaultdict(lambda: [0, 0])
    for row in rows:
        for key in ((row["family"], row["steps"]), ("all", row["steps"])):
            table[key][0] += row["right"]
            table[key][1] += 1
    summary = {f"{f}/{n}": {"right": a, "of": b, "acc": round(a / b, 4)}
               for (f, n), (a, b) in sorted(table.items(), key=str)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"weights": args.weights, "seconds": round(time.time() - start),
                                          "summary": summary, "rows": rows}, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    for k, v in summary.items():
        print(f"{k:14} {v['right']:5}/{v['of']:<5} {v['acc']:.3f}")
    print(f"{time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
