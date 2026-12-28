"""Which words the training books use most: lemmas, category-balanced.

    python -m nsm.lexicon.books --lang uk --top 4000 > uk.tsv

Reads the works of the training manifest (`civilization_books/quality/
training.jsonl`) and never the held ones. Each work's word tokens are
counted by lemma (`dictionary.lemmas`); a work weighs the same as any
other of its category (`sources/book_categories.tsv`), and each of the
categories the language's works fall in weighs the same: a lemma's score
is the mean over the categories of its mean share of a work's tokens.
So the sixty novels of a language do not outvote its four science books,
and one long work does not outvote the short ones beside it.

A proper name is no lemma here: a word the dictionary knows only as a
name, or that the books write with a capital nearly every time.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

from nsm.lexicon import dictionary

ROOT = Path(__file__).resolve().parent.parent.parent
BOOKS = ROOT / "civilization_books"
MANIFEST = BOOKS / "quality" / "training.jsonl"
CATEGORIES = Path(__file__).resolve().parent / "sources" / "book_categories.tsv"
WORD = re.compile(r"[^\W\d_]+(?:['’ʼ][^\W\d_]+)*")
CAPITAL = 0.8        # a word written with a capital this often is a name


def categories() -> dict[str, str]:
    rows = [line.split("\t") for line in CATEGORIES.read_text(encoding="utf-8").splitlines()
            if line and not line.startswith("#")][1:]
    return {book: category for book, category in rows}


def works(code: str) -> list[dict]:
    """The language's works of the training manifest."""
    found = []
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        work = json.loads(line)
        if work["language"] == code and work.get("selected_for_training"):
            found.append(work)
    return found


@cache
def counts(code: str) -> tuple[tuple[str, str, Counter], ...]:
    """Each work: its id, its category and its tokens as written."""
    cats = categories()
    return tuple((str(w["book_id"]), cats[str(w["book_id"])],
                  Counter(WORD.findall((BOOKS / w["clean_path"]).read_text(encoding="utf-8"))))
                 for w in works(code))


@cache
def tokens(code: str) -> Counter:
    """Every word token of the language's training works, in lower case."""
    total: Counter = Counter()
    for _, _, c in counts(code):
        for word, n in c.items():
            total[word.lower()] += n
    return total


def names(code: str) -> frozenset[str]:
    """Words the books write with a capital nearly every time."""
    upper: Counter = Counter()
    every: Counter = Counter()
    for _, _, c in counts(code):
        for word, n in c.items():
            every[word.lower()] += n
            if word[:1].isupper():
                upper[word.lower()] += n
    return frozenset(w for w, n in every.items() if upper[w] >= CAPITAL * n)


def scores(code: str) -> dict[tuple[str, str], float]:
    """(lemma, part of speech) → its category-balanced share of tokens."""
    lemmas = dictionary.lemmas(code)
    proper = names(code)
    by_category: dict[str, list[dict]] = defaultdict(list)
    for _, category, c in counts(code):
        total = sum(c.values())
        share: dict = defaultdict(float)
        for word, n in c.items():
            low = word.lower()
            if low in proper:
                continue
            found = lemmas(low)
            for lemma in found:
                share[lemma] += n / total / len(found)
        by_category[category].append(share)
    result: dict = defaultdict(float)
    for shares in by_category.values():
        for share in shares:
            for lemma, s in share.items():
                result[lemma] += s / len(shares) / len(by_category)
    return dict(result)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lang", required=True)
    parser.add_argument("--top", type=int, default=4000)
    args = parser.parse_args()
    ranked = sorted(scores(args.lang).items(), key=lambda kv: -kv[1])[:args.top]
    print("lemma\tpos\tscore")
    for (lemma, pos), score in ranked:
        print(f"{lemma}\t{pos}\t{score * 1e6:.1f}")


if __name__ == "__main__":
    main()
