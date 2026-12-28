"""Audit generated training exposure by book lemma. Write one CSV row per language and lemma.

    python -m nsm.book_coverage > coverage.csv
    python -m nsm.book_coverage --datasets datasets > released.csv
    python -m nsm.book_coverage --senses             # the book senses, a row a language

This counts explicitly targeted meanings. It does not award credit for a
substring, an unasked distractor, or a situation reused in the other direction.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from nsm import concepts, release
from nsm.core import application, meaning, words
from nsm.core.corpus import Item
from nsm.core.realize import Language


SUPPORT = {"cell", "ear", "zero", "sound"}


def ranked() -> dict[str, str]:
    return {key[5:]: senses[0] for key, senses in concepts.loaded().world.items()
            if key.startswith("book:") and key[5:] not in SUPPORT}


def coverage(lang: Language, datasets: Path | None = None) -> list[dict]:
    c = concepts.loaded()
    held = release.Held.of(lang)
    released = {}
    if datasets is not None:
        for split in release.PARTS:
            path = datasets / lang.code / f"{split}.txt"
            released[split] = set(path.read_text(encoding="utf-8").rstrip("\n").split("\n\n"))

    def partition(item: Item) -> str:
        expected = release.split_of(item, held)
        if released:
            actual = [name for name, texts in released.items() if item.text in texts]
            if actual != [expected]:
                raise ValueError(f"{lang.code}: expected {expected}, found {actual}: {item.text}")
        return expected

    labels = words.headwords(lang)
    targets = set(ranked().values())
    base = Counter()
    deeper = defaultdict(set)
    for entry, name, text in meaning.records(lang):
        if entry.id not in targets:
            continue
        item = Item(type="meaning", word=name, text=text)
        if partition(item) == "train":
            if entry.index:
                deeper[entry.id].add(entry.level)
            else:
                base[entry.id] += 1

    train, valid = set(), set()
    situations = defaultdict(set)
    answers = Counter()
    levels = defaultdict(set)
    for q in words.fits(lang):
        item = Item(type="words", text=words.render(lang, q), tags=q.tags)
        if partition(item) == "train":
            train.add(q.text)
            situations[q.key].add(q.text)
            answers[q.key, "fit"] += 1
            levels[q.key].add(concepts.level_of(concepts.word_ids(q)))
    for r, text in application.records(lang):
        item = Item(type="application", text=text, tags=r.tags)
        split = partition(item)
        options = [line[3:] for line in text.splitlines()[:-2]]
        if split == "train":
            train.update(options)
            index, = [i for i, case in enumerate(r.cases) if case.role == r.ask]
            situations[r.ask].add(options[index])
            answers[r.ask, "application"] += 1
            levels[r.ask].add(concepts.level_of(concepts.application_ids(r)))
        else:
            valid.update(options)
            answers[r.ask, split] += 1
    if train & valid:
        raise ValueError(f"{lang.code}: passages reused across splits: {sorted(train & valid)}")

    rows = []
    for rank, (key, sense) in enumerate(ranked().items(), 1):
        primitive = sense in c.primes
        layer = 0 if primitive else c.levels[sense]
        rows.append(dict(rank=rank, lemma=key, language=lang.code, headword=labels[key],
                         sense=sense, primitive=primitive, layer=layer,
                         definitions=base[sense], deeper_layers=sorted(deeper[sense]),
                         fit=answers[key, "fit"], application=answers[key, "application"],
                         situations=len(situations[key]), practice_layers=sorted(levels[key]),
                         valid=answers[key, "valid"], probe=answers[key, "probe"]))
    return rows


def senses_report(lang: Language) -> dict:
    """The book senses in one language (nsm/lexicon/senses.py): how many it
    defines of the network's cards, its definition and vocabulary records
    and their training split, and the words it says for another."""
    from nsm.core import vocabulary
    from nsm.lexicon import senses
    c = concepts.loaded()
    held = release.Held.of(lang)
    net = senses.network()
    cards = [i for i in net if i in c.cards]
    defined = {r["id"] for r in meaning.source(lang.code) if r.get("senses")}
    split = Counter()
    for entry, name, text in meaning.records(lang):
        if entry.id in net:
            split["meaning:" + release.split_of(Item(type="meaning", word=name, text=text), held)] += 1
    for r, text in vocabulary.records(lang):
        split["vocabulary:" + release.split_of(Item(type="vocabulary", text=text), held)] += 1
    return dict(language=lang.code, cards=len(cards), defined=len(defined),
                synonyms=len(vocabulary.synonyms(lang.code)),
                meaning_train=split["meaning:train"], meaning_other=sum(
                    n for k, n in split.items() if k.startswith("meaning:") and k != "meaning:train"),
                vocabulary_train=split["vocabulary:train"], vocabulary_other=sum(
                    n for k, n in split.items() if k.startswith("vocabulary:") and k != "vocabulary:train"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, help="verify the texts against these released splits")
    parser.add_argument("--senses", action="store_true",
                        help="one row a language for the book senses instead")
    args = parser.parse_args()
    if args.senses:
        rows = [senses_report(Language.load(code)) for code in Language.available()]
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return
    rows = [r for code in Language.available() for r in coverage(Language.load(code), args.datasets)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
