"""How many decisive words a tokenizer splits (PREREG.md): the deciding word of each
contrast answer, the values pretend turns and, for comparison, the names at their
first mention, read from every one-pass record and `WHOLE_STORIES` stories a
language, as `training.tokenizer.decisive_words` reads them.

    python -m experiments.decisive.splitcount                      # T0's tokenizer for this release
    python -m experiments.decisive.splitcount --tokenizer <name>   # another one
"""

from __future__ import annotations

import argparse
import collections
import json
import tomllib
from pathlib import Path

from training import common, tokenizer

HERE = Path(__file__).parent
LANGS = ("uk", "en", "es", "pl", "de", "fr")


def count(tok, langs=LANGS) -> dict:
    """Per language and kind: occurrences, how many of them a split word, distinct
    words, how many of them split, and the most split ones."""
    from nsm.__main__ import build
    from nsm.release import ONE_PASS
    found = {}
    for lang in langs:
        items = build(list(ONE_PASS), lang, 0, 99, 0, marks=True) + build(
            ["stories"], lang, tokenizer.WHOLE_STORIES, 99, 0, marks=True)
        counts = collections.defaultdict(collections.Counter)
        words: dict[str, dict[str, int]] = collections.defaultdict(dict)

        def seen(kind: str, word: str) -> None:
            n = words[kind].setdefault(word, len(tok.encode(" " + word, add_special_tokens=False).ids))
            counts[kind]["occurrences"] += 1
            counts[kind]["split"] += n > 1

        for item in items:
            answers = [line[2:] for line in item.text.split("\n") if line.startswith("< ")]
            for m in item.marks:
                if m.role == "free":
                    for w in tokenizer.WORD.findall(m.text):
                        seen("names" if m.family.startswith("name") else "values", w)
                elif m.shortcut and 0 <= m.answer < len(answers):
                    w = tokenizer.deciding_word(answers[m.answer], m.shortcut)
                    if w:
                        seen("decisions", w)
        found[lang] = {kind: {"occurrences": c["occurrences"], "split_occurrences": c["split"],
                              "words": len(words[kind]), "split_words": sum(v > 1 for v in words[kind].values()),
                              "split_examples": sorted((w for w, v in words[kind].items() if v > 1),
                                                       key=lambda w: -words[kind][w])[:8]}
                       for kind, c in counts.items()}
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tokenizer", help="a tokenizer's folder name; T0's for this release by default")
    ap.add_argument("--out", type=Path, default=HERE / "splitcount.json")
    a = ap.parse_args()
    if a.tokenizer is None:
        cfg = tomllib.loads((common.REPO / "training/configs/qwen3-s-c-fast-x3-det.toml").read_text(encoding="utf-8"))
        a.tokenizer = tokenizer.for_config(cfg, common.stats()["version"])
    found = count(tokenizer.load(a.tokenizer))
    a.out.write_text(json.dumps({"tokenizer": a.tokenizer, "languages": found}, ensure_ascii=False, indent=1) + "\n",
                     encoding="utf-8")
    for lang, kinds in found.items():
        print(lang, {k: f"{v['split_words']}/{v['words']} words, {v['split_occurrences']}/{v['occurrences']} times"
                     for k, v in kinds.items()})


if __name__ == "__main__":
    main()
