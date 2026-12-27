"""What a model must beat, evaluated as a run is: gzip, and the majority answer.

    python -m training.baselines

- gzip: bits per character of `gzip -9` on each split's file.
- majority: the answer to a question is the most common answer, in
  `train`, to questions that begin with the same two words (in that
  language); a question whose first two words train never asks gets the
  language's most common answer. Scored on the answers of `valid` and
  `probe` (the same records a model is scored on: those that fit its
  context) and on `bench/`, by the bench's rules.

Written to `training/runs/baselines/d<version>/`.
"""

from __future__ import annotations

import gzip
import re
from collections import Counter, defaultdict

from training import bench, data, evaluate, tokenizer
from training.common import RUNS, dataset, records, write_json

LANGS = ("en", "es", "pl", "uk")
WORD = re.compile(r"\w+(?:['’]\w+)*")
CONTEXT = 512


def key(question: str) -> str:
    return " ".join(w.lower() for w in WORD.findall(question)[:2])


def pairs(text: str):
    """(question, answer, line number of the answer) of a record: an answer
    line and the question line just before it."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if line.startswith("< ") and i and lines[i - 1].startswith("> "):
            yield lines[i - 1][2:], line[2:], i
        elif line.startswith("< "):
            yield "", line[2:], i


class Majority:
    def __init__(self, lang: str):
        self.by_key: dict[str, Counter] = defaultdict(Counter)
        self.all: Counter = Counter()
        for text in records(lang, "train"):
            for question, answer, _ in pairs(text):
                self.by_key[key(question)][answer] += 1
                self.all[answer] += 1

    def __call__(self, question: str) -> str:
        found = self.by_key.get(key(question))
        return (found or self.all).most_common(1)[0][0]


def gzip_bpc(lang: str, split: str) -> float:
    text = "\n\n".join(records(lang, split)) + "\n"
    return 8 * len(gzip.compress(text.encode("utf-8"), 9)) / len(text)


def main() -> None:
    data_info = dataset(LANGS)
    version = data_info["version"]
    tok = tokenizer.load(tokenizer.ensure(8192, version))      # digits split, as every model reads them
    out = RUNS / "baselines" / f"d{version}"
    rows, results = [], {}
    majority = {lang: Majority(lang) for lang in LANGS}
    for lang in LANGS:
        types = data.types(lang)
        for split in ("valid", "probe"):
            recs = data.fitting(data.encode(tok, lang, split, types), CONTEXT)
            right = total = 0
            for rec in recs:
                for question, answer, line in pairs(rec.text):
                    guess = majority[lang](question)
                    ok = guess == answer
                    rows.append({"lang": lang, "split": split, "record": rec.index, "line": line,
                                 "type": rec.type, "right": ok, "gold": answer, "predicted": guess})
                    right += ok
                    total += 1
            results[f"{split}/{lang}"] = {"gzip_bpc": gzip_bpc(lang, split), "answers": total,
                                          "right": right, "accuracy": right / total}
    for split in ("valid", "probe"):
        found = [v for k, v in results.items() if k.startswith(f"{split}/")]
        results[f"{split}/mean"] = {k: sum(f[k] for f in found) / len(found) for k in ("gzip_bpc", "accuracy")}
    bench_rows = bench.ask_all(lambda lang, question, prompt: majority[lang](question or ""))
    bench.write(out / "bench.jsonl", bench_rows)
    evaluate.write_rows(out / "answers.jsonl.gz", rows)
    write_json(out / "summary.json", {"model": "baselines", "dataset": version, "results": results,
                                     "by_type": evaluate.by_type(rows), "bench": bench.totals(bench_rows),
                                     "method": __doc__.split("\n\n")[1].strip()})
    for k, v in results.items():
        print(k, {name: round(x, 3) for name, x in v.items() if isinstance(x, float)})
    print("bench", bench.totals(bench_rows)["all"])


if __name__ == "__main__":
    main()
