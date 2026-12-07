"""Build the published datasets in `datasets/`: deterministic, deduplicated.

    python -m nsm.release                      # all languages
    python -m nsm.release --lang uk --stories 5000

Stories are drawn in chunks with a fixed seed until `--stories` unique
texts are collected or `--max-draws` is spent. Every language gets the
arithmetic records, one pass over the sums. Ukrainian also gets the
dictionary records (defrule, define, name, newword): `defrule` from
50,000 draws, the word-bound types from 1,000 passes over the dictionary,
both deduplicated. A record not closed over the lexicon is dropped. Each
record goes to `train` or `valid` by a hash of its text, so the split
stays stable when the dataset grows. A record that shows one of the
`PROBE` combinations goes to `probe` instead, so train never has it.

Per language, in `datasets/<lang>/`:

  train.txt         training text, records separated by a blank line
  valid.txt         held-out records (about 1 in 20), same format
  probe.txt         records with combinations train never shows
  records.yaml      every record with its type, layer, word and split
  sample.yaml       one record of each type

and `datasets/stats.json` plus the size and coverage tables in
`datasets/README.md` and in the main README (between the `dataset-stats`
and `coverage` markers). Coverage (`nsm/coverage.py`): stories per pack,
objects named, and in Ukrainian the NSM primes said.
Plain UTF-8 with LF, so the files read and diff as text. Same
arguments, same bytes.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
import zlib
from collections import Counter
from pathlib import Path

from nsm import coverage
from nsm.__main__ import build
from nsm.core import yamlio
from nsm.core.corpus import Item
from nsm.core.realize import Language
from nsm.core.story import Library
from nsm.lexicon.model import Lexicon

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "datasets"
README = REPO / "README.md"
SIZE = ("<!-- dataset-stats:start -->", "<!-- dataset-stats:end -->")
COVERAGE = ("<!-- coverage:start -->", "<!-- coverage:end -->")
RARE = 10                   # a prime said fewer times than this is listed
CHUNK = 5000                # scenes drawn per call to `build`
VALID_EVERY = 20            # 1 record in 20 goes to `valid`
# Held out of train and valid altogether: train shows green things and
# balls, red things and cups, but never a green ball or a red cup; it
# shows 3, 4 and 7 in other sums, never 3 + 4 = 7. A model that composes
# answers these; one that memorizes does not.
PROBE = frozenset({"ball:green", "cup:red", "apple:yellow", "sum:3+4", "sum:2+6"})
PARTS = ("train", "valid", "probe")
DICTIONARY = ["define", "name", "newword"]
UK_EXTRA = {"defrule", *DICTIONARY}
NOT_STORIES = {"arithmetic", *UK_EXTRA}
DEFRULE_DRAWS = 50_000
DICTIONARY_PASSES = 1000    # `define` saturates near 120 texts, `newword` keeps growing
WORD = re.compile(r"\w+(?:['’]\w+)*")


def stories(lang: str, target: int, max_draws: int, seed: int):
    """Unique closed stories, and the uniqueness curve [(draws, unique)]."""
    seen: dict[str, Item] = {}
    curve, draws = [], 0
    while len(seen) < target and draws < max_draws:
        for item in build(["stories"], lang, CHUNK, 99, seed + draws):
            if item.closed:
                seen.setdefault(item.text, item)
        draws += CHUNK
        curve.append((draws, len(seen)))
    return list(seen.values())[:target], curve


def dictionary(seed: int) -> list[Item]:
    """Ukrainian dictionary records, deduplicated."""
    seen: dict[str, Item] = {}
    for item in build(["defrule"], "uk", DEFRULE_DRAWS, 99, seed):
        if item.closed:
            seen.setdefault(item.text, item)
    for n in range(DICTIONARY_PASSES):
        for item in build(DICTIONARY, "uk", 0, 99, seed + n):
            if item.closed:
                seen.setdefault(item.text, item)
    return list(seen.values())


def split_of(item: Item) -> str:
    if item.tags & PROBE:
        return "probe"
    return "valid" if zlib.crc32(item.text.encode("utf-8")) % VALID_EVERY == 0 else "train"


def total(s: dict, key: str) -> int:
    """A size summed over the parts a language has."""
    return sum(s[part][key] for part in PARTS if part in s)


def write_text(path: Path, text: str) -> int:
    """Write UTF-8 with LF line ends; returns the size in bytes."""
    path.write_text(text, encoding="utf-8", newline="\n")
    return path.stat().st_size


def gzipped(text: str) -> int:
    """Size after `gzip -9` — how much information the text really holds."""
    return len(gzip.compress(text.encode("utf-8"), compresslevel=9, mtime=0))


def release(lang: str, target: int, max_draws: int, seed: int) -> dict:
    items, curve = stories(lang, target, max_draws, seed)
    items += build(["arithmetic"], lang, 0, 99, seed)
    if lang == "uk":
        items += dictionary(seed)
    broken = [i for i in items if "{" in i.text or "}" in i.text]
    if broken:
        raise SystemExit(f"{lang}: unfilled slot in {broken[0].type}: {broken[0].text}")
    random.Random(seed).shuffle(items)

    folder = OUT / lang
    folder.mkdir(parents=True, exist_ok=True)
    parts: dict[str, list[str]] = {part: [] for part in PARTS}
    records = []
    for item in items:
        part = split_of(item)
        parts[part].append(item.text)
        record = {"type": item.type, "split": part}
        if item.layer:
            record["layer"] = item.layer
        if item.word:
            record["word"] = item.word
        record["text"] = item.text
        records.append(record)

    stats = {"records": len(items), "draws": curve[-1][0], "curve": curve}
    for part, texts in parts.items():
        text = "\n\n".join(texts) + "\n"
        stats[part] = {"records": len(texts), "chars": len(text),
                       "bytes": write_text(folder / f"{part}.txt", text),
                       "gz_bytes": gzipped(text)}
    stats["records_bytes"] = write_text(
        folder / "records.yaml", yamlio.dumps(records, block_keys=frozenset({"text"})))

    every = "\n\n".join(i.text for i in items)
    words = [w.lower() for w in WORD.findall(every)]
    stats["words"] = len(words)
    stats["vocabulary"] = len(set(words))
    stats["alphabet"] = len(set(every))
    stats["types"] = dict(sorted(Counter(i.type for i in items).items()))
    library = Library.load()
    stats["packs"] = coverage.packs(items, library)
    stats["objects"] = coverage.objects(Language.load(lang), library, set(words))
    if lang == "uk":
        stats["primes"] = coverage.primes(words, Lexicon.load())

    first: dict[str, dict] = {}
    for record in records:
        first.setdefault(record["type"], record)
    write_text(folder / "sample.yaml",
               yamlio.dumps([first[t] for t in sorted(first)],
                            block_keys=frozenset({"text"})))
    return stats


def num(n: int) -> str:
    return f"{n:,}" if n else "—"


def kb(n: int) -> str:
    return f"{n / 1024:,.0f} KB" if n < 1024 ** 2 else f"{n / 1024 ** 2:,.1f} MB"


def size_table(stats: dict) -> str:
    """The Markdown table shared by both READMEs."""
    langs = stats["languages"]
    rows = [
        "| | " + " | ".join(f"`{code}`" for code in langs) + " |",
        "|---|" + "---:|" * len(langs),
    ]

    def row(title, value):
        rows.append(f"| {title} | " + " | ".join(value(s) for s in langs.values()) + " |")

    row("records (train + valid + probe)", lambda s: " + ".join(
        f"{s[part]['records']:,}" for part in PARTS if part in s))
    row("unique stories", lambda s: num(sum(n for t, n in s["types"].items()
                                           if t not in NOT_STORIES)))
    row("arithmetic records", lambda s: num(s["types"].get("arithmetic", 0)))
    row("dictionary records (uk only)", lambda s: num(sum(
        n for t, n in s["types"].items() if t in UK_EXTRA)))
    row("scenes drawn", lambda s: f"{s['draws']:,}")
    row("new texts in last chunk", lambda s: f"{novelty(s['curve']):.0%}")
    row("characters", lambda s: f"{total(s, 'chars'):,}")
    row("words (tokens)", lambda s: f"{s['words']:,}")
    row("distinct word forms", lambda s: f"{s['vocabulary']:,}")
    row("distinct characters", lambda s: f"{s['alphabet']}")
    row("UTF-8 size", lambda s: kb(total(s, 'bytes')))
    row("same text after `gzip -9`", lambda s: kb(total(s, 'gz_bytes')))
    return "\n".join(rows)


def coverage_table(stats: dict) -> str:
    """Stories per pack, objects named, primes said — shared by both READMEs."""
    langs = stats["languages"]
    packs = [s.get("packs", {}) for s in langs.values()]
    names = sorted({p for found in packs for p in found},
                   key=lambda p: -sum(found.get(p, 0) for found in packs))
    rows = ["| stories per pack | " + " | ".join(f"`{c}`" for c in langs) + " |",
            "|---|" + "---:|" * len(langs)]
    for name in names:
        rows.append(f"| `{name}` | " + " | ".join(
            f"{found.get(name, 0):,} ({found.get(name, 0) / (sum(found.values()) or 1):.0%})"
            for found in packs) + " |")
    rows.append("| objects named | " + " | ".join(
        f"{s['objects']['named']} of {s['objects']['of']}" if "objects" in s else "—"
        for s in langs.values()) + " |")
    text = "\n".join(rows)
    never = sorted({o for s in langs.values() for o in s.get("objects", {}).get("never", [])})
    if never:
        text += f"\n\nObjects never named: {', '.join(never)}."
    primes = (langs.get("uk") or {}).get("primes")
    if primes:
        unsaid = [p for p, n in primes.items() if not n]
        rare = [f"{p} ({n})" for p, n in primes.items() if 0 < n < RARE]
        text += (f"\n\nNSM primes said in `uk`: {len(primes) - len(unsaid)} of {len(primes)}, "
                 f"counted by exponent, so a count is an upper bound: «мала» is SMALL "
                 f"and also \"she had\". Never: {', '.join(unsaid) or 'none'}. "
                 f"Fewer than {RARE} times: {', '.join(rare) or 'none'}.")
    return text


def novelty(curve: list) -> float:
    """Share of new texts in the last chunk: how far from saturation we stopped."""
    if len(curve) < 2:
        return curve[0][1] / curve[0][0]
    (d0, u0), (d1, u1) = curve[-2], curve[-1]
    return (u1 - u0) / (d1 - d0)


def type_table(stats: dict) -> str:
    langs = stats["languages"]
    names = sorted({t for s in langs.values() for t in s["types"]})
    rows = ["| type | " + " | ".join(f"`{c}`" for c in langs) + " |",
            "|---|" + "---:|" * len(langs)]
    for name in names:
        rows.append(f"| `{name}` | " + " | ".join(
            num(s["types"].get(name, 0)) for s in langs.values()) + " |")
    return "\n".join(rows)


def dataset_readme(stats: dict) -> str:
    return f"""# Datasets

Generated by `python -m nsm.release` (seed {stats['seed']}, up to
{stats['target']:,} unique stories per language). Do not edit by hand:
rebuild instead. Same code and arguments give the same bytes.

## Files

Per language, in `<lang>/`:

| File | Content |
|---|---|
| `train.txt` | training text: records separated by one blank line, LF, UTF-8 |
| `valid.txt` | held-out records, same format (a record goes here when `crc32(text) % {VALID_EVERY} == 0`) |
| `probe.txt` | records with a combination train never shows: {', '.join(f'`{p}`' for p in sorted(PROBE))} |
| `records.yaml` | every record with `type`, `split`, `layer`, `word`, `text` |
| `sample.yaml` | the first record of each type — small enough to read in the browser |

`stats.json` holds the numbers below plus the uniqueness curve
(scenes drawn → unique stories) for each language.

```python
from pathlib import Path
records = Path("datasets/en/train.txt").read_text(encoding="utf-8").split("\\n\\n")
```

## Size

{size_table(stats)}

## Records per type

{type_table(stats)}

## Coverage

{coverage_table(stats)}
"""


def update_readme(stats: dict) -> None:
    """Refresh the size and coverage tables in the main README, where it
    has their markers."""
    if not README.exists():
        return
    text = README.read_text(encoding="utf-8")
    for (start, end), table in ((SIZE, size_table), (COVERAGE, coverage_table)):
        if start in text and end in text:
            head, rest = text.split(start, 1)
            _, tail = rest.split(end, 1)
            text = f"{head}{start}\n{table(stats)}\n{end}{tail}"
    write_text(README, text)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lang", default="", help="comma-separated; all by default")
    ap.add_argument("--stories", type=int, default=25_000,
                    help="unique stories per language")
    ap.add_argument("--max-draws", type=int, default=200_000,
                    help="give up after this many scenes per language")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    stats_path = OUT / "stats.json"
    old = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    langs = a.lang.split(",") if a.lang else Language.available()
    stats = {"seed": a.seed, "target": a.stories,
             "packs": sorted(Library.load().packs),
             "languages": {code: old.get("languages", {}).get(code) for code in
                           sorted(set(langs) | set(old.get("languages", {})))}}
    for code in langs:
        stats["languages"][code] = release(code, a.stories, a.max_draws, a.seed)
        s = stats["languages"][code]
        print(f"{code}: {s['records']:,} records from {s['draws']:,} draws, "
              f"{total(s, 'chars'):,} chars")
    write_text(stats_path, json.dumps(stats, ensure_ascii=False, indent=1) + "\n")
    write_text(OUT / "README.md", dataset_readme(stats))
    update_readme(stats)
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
