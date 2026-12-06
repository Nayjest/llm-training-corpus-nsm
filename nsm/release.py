"""Build the published datasets in `datasets/`: deterministic, deduplicated.

    python -m nsm.release                      # all languages
    python -m nsm.release --lang uk --stories 5000

Stories are drawn in chunks with a fixed seed until `--stories` unique
texts are collected or `--max-draws` is spent. Ukrainian also gets the
dictionary records (defrule, define, name, newword): `defrule` from
50,000 draws, the word-bound types from 1,000 passes over the dictionary,
both deduplicated. A record not closed over the lexicon is dropped. Each
record goes to `train` or `valid` by a hash of its text, so the split
stays stable when the dataset grows.

Per language, in `datasets/<lang>/`:

  train.txt.gz      training text, records separated by a blank line
  valid.txt.gz      held-out records (about 1 in 20), same format
  records.yaml.gz   every record with its type, layer, word and split
  sample.yaml       one record of each type, uncompressed

and `datasets/stats.json` plus the size table in `datasets/README.md`
and in the main README (between the `dataset-stats` markers).
Same arguments, same bytes: gzip headers carry no timestamp.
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

from nsm.__main__ import build
from nsm.core import yamlio
from nsm.core.corpus import Item
from nsm.core.realize import Language
from nsm.core.story import Library

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "datasets"
README = REPO / "README.md"
MARKERS = ("<!-- dataset-stats:start -->", "<!-- dataset-stats:end -->")
CHUNK = 5000                # scenes drawn per call to `build`
VALID_EVERY = 20            # 1 record in 20 goes to `valid`
DICTIONARY = ["define", "name", "newword"]
UK_EXTRA = {"defrule", *DICTIONARY}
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
        seen.setdefault(item.text, item)
    for n in range(DICTIONARY_PASSES):
        for item in build(DICTIONARY, "uk", 0, 99, seed + n):
            if item.closed:
                seen.setdefault(item.text, item)
    return list(seen.values())


def split_of(text: str) -> str:
    return "valid" if zlib.crc32(text.encode("utf-8")) % VALID_EVERY == 0 else "train"


def write_gz(path: Path, text: str) -> int:
    """Reproducible gzip (no timestamp, no file name); returns its size."""
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="",
                                               mtime=0, compresslevel=9) as gz:
        gz.write(text.encode("utf-8"))
    return path.stat().st_size


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def release(lang: str, target: int, max_draws: int, seed: int) -> dict:
    items, curve = stories(lang, target, max_draws, seed)
    if lang == "uk":
        items += dictionary(seed)
    broken = [i for i in items if "{" in i.text or "}" in i.text]
    if broken:
        raise SystemExit(f"{lang}: unfilled slot in {broken[0].type}: {broken[0].text}")
    random.Random(seed).shuffle(items)

    folder = OUT / lang
    folder.mkdir(parents=True, exist_ok=True)
    parts = {"train": [], "valid": []}
    records = []
    for item in items:
        part = split_of(item.text)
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
                       "bytes": len(text.encode("utf-8")),
                       "gz_bytes": write_gz(folder / f"{part}.txt.gz", text)}
    stats["records_gz_bytes"] = write_gz(
        folder / "records.yaml.gz", yamlio.dumps(records, block_keys=frozenset({"text"})))

    every = "\n\n".join(i.text for i in items)
    words = [w.lower() for w in WORD.findall(every)]
    stats["words"] = len(words)
    stats["vocabulary"] = len(set(words))
    stats["alphabet"] = len(set(every))
    stats["types"] = dict(sorted(Counter(i.type for i in items).items()))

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

    row("records (train + valid)", lambda s: f"{s['train']['records']:,} + {s['valid']['records']:,}")
    row("unique stories", lambda s: num(sum(n for t, n in s["types"].items()
                                           if t not in UK_EXTRA)))
    row("dictionary records (uk only)", lambda s: num(sum(
        n for t, n in s["types"].items() if t in UK_EXTRA)))
    row("scenes drawn", lambda s: f"{s['draws']:,}")
    row("new texts in last chunk", lambda s: f"{novelty(s['curve']):.0%}")
    row("characters", lambda s: f"{s['train']['chars'] + s['valid']['chars']:,}")
    row("words (tokens)", lambda s: f"{s['words']:,}")
    row("distinct word forms", lambda s: f"{s['vocabulary']:,}")
    row("distinct characters", lambda s: f"{s['alphabet']}")
    row("UTF-8 size", lambda s: kb(s['train']['bytes'] + s['valid']['bytes']))
    row("gzipped `*.txt.gz`", lambda s: kb(s['train']['gz_bytes'] + s['valid']['gz_bytes']))
    return "\n".join(rows)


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
| `train.txt.gz` | training text: records separated by one blank line, LF, UTF-8 |
| `valid.txt.gz` | held-out records, same format (a record goes here when `crc32(text) % {VALID_EVERY} == 0`) |
| `records.yaml.gz` | every record with `type`, `split`, `layer`, `word`, `text` |
| `sample.yaml` | the first record of each type, uncompressed, for browsing |

`stats.json` holds the numbers below plus the uniqueness curve
(scenes drawn → unique stories) for each language.

```python
import gzip
records = gzip.open("datasets/en/train.txt.gz", "rt", encoding="utf-8").read().split("\\n\\n")
```

## Size

{size_table(stats)}

## Records per type

{type_table(stats)}
"""


def update_readme(stats: dict) -> None:
    """Refresh the size table in the main README, if it has the markers."""
    if not README.exists():
        return
    text = README.read_text(encoding="utf-8")
    start, end = MARKERS
    if start not in text or end not in text:
        return
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    write_text(README, f"{head}{start}\n{size_table(stats)}\n{end}{tail}")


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
              f"{s['train']['chars'] + s['valid']['chars']:,} chars")
    write_text(stats_path, json.dumps(stats, ensure_ascii=False, indent=1) + "\n")
    write_text(OUT / "README.md", dataset_readme(stats))
    update_readme(stats)
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
