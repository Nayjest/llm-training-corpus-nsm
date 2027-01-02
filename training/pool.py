"""A larger train split than the release's, for runs that read fresh records instead of
the same ones again (`[data] pool = K` in a config):

    python -m training.pool 5                  # builds training/pools/d<version>-x5/
    python -m training.pool 10 --fresh         # builds training/pools/d<version>-x10-fresh/

The pool is the release's train split, then the new records: `K` times the release's
`--stories` target of unique stories, drawn in the release's own chunks (its first
stories are the release's), and `K` times its talks, in seeds past the release's. A new
record goes in only where the release itself would put it in train (`split_of`, so a
record valid or probe would hold stays out), and never with a text of the release's
valid or probe. Same version, same `K`, same bytes, on any machine.

Without `--fresh` (`[data] fresh`), only stories and talks are drawn anew: every other
type is the release's, and a run reads it `K` times an epoch (`FIXED`), so each of them
comes as often as in a run on the release, while a story comes about `K` times less often.

With `--fresh` the pool also draws `K - 1` fresh passes of the one-pass types (`DRAWN`:
`release.ONE_PASS` but `OWN`), each in `draws.salted(n)` (nsm/core/draws.py): the same
generators with other draws. A pass adds the records the release has not: a type that
draws its records (a sum, a chat, a syllogism) gives nearly a new release of them, a type
that enumerates its data (every hour of the dial) gives nothing. Every type keeps its
share of the release (docs/data-supply.md): a type of `n` release records gets `K·n`
reads an epoch, spread over the `u` records the pool has of it (`reads.json`, each
record's reads). So a type the passes renew is read about once, a bounded one `K` times,
one in between `K·n/u` times, and the mix an epoch reads is the release's at any `K`. The
types of `FIXED_FRESH` (the Ukrainian dictionary, the grouped families and `OWN`, which
training renews by streams of its own: the access rotation, the structured records) are
read `K` times, as without `--fresh`.

Per language, in `training/pools/d<version>-x<K>[-fresh]/<lang>/`: `train.txt` (records
separated by a blank line, as the release's), `types.json` (each record's type, by text)
(a list in the file's order with `--fresh`) and, with `--fresh`, `reads.json` (each
record's reads an epoch, in the file's order).
When the curriculum needs levels, `layers.json` holds the layers of the extra draws in
order. `meta.json` holds the counts, per drawn type what the passes added, and the sha256
of every file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from nsm import release
from nsm.core import draws
from nsm.core.realize import Language
from training import common, data

POOLS = common.REPO / "training" / "pools"
FIXED = frozenset({*release.ONE_PASS, *release.UK_EXTRA, *release.GROUPED})
OWN = frozenset({"access", "structured"})      # renewed while training, by streams of their own
DRAWN = tuple(kind for kind in release.ONE_PASS if kind not in OWN)
FIXED_FRESH = frozenset({*OWN, *release.UK_EXTRA, *release.GROUPED})
NL = "\n"


def folder(version: str, k: int, fresh: bool = False) -> Path:
    return POOLS / f"d{version}-x{k}{'-fresh' if fresh else ''}"


def fixed(fresh: bool) -> frozenset:
    """The types a run on the pool reads `K` times an epoch."""
    return FIXED_FRESH if fresh else FIXED


def fresh(items, held, release_texts: set[str]) -> list:
    """The drawn records a pool adds: each text once, where the release would put it
    in train, and none the release has (its train is in the pool already; its valid
    and probe must stay out)."""
    return [item for item in release.unique(items)
            if release.split_of(item, held) == "train" and item.text.strip(NL) not in release_texts]


def one_pass(lang: str, n: int, seed: int) -> list:
    """Fresh pass `n` of the drawn one-pass types (`draws.salted`). Runs in a worker process."""
    from nsm.__main__ import build
    with draws.salted(n):
        return build(list(DRAWN), lang, 0, 99, seed + n)


def spread(kinds: list[str], texts: list[str], k: int, release_counts: Counter) -> list[int]:
    """Each record's reads an epoch: a drawn type of `n` release records has `k·n`, spread
    over its records as evenly as can be, the one read more often chosen by a hash of its
    text; every other record one (`FIXED_FRESH` takes its `k` from the run's weights)."""
    reads = [1] * len(texts)
    by_type: dict[str, list[int]] = {}
    for i, kind in enumerate(kinds):
        if kind in release_counts:
            by_type.setdefault(kind, []).append(i)
    for kind, at in by_type.items():
        total = k * release_counts[kind]
        base, extra = divmod(total, len(at))
        more = set(sorted(at, key=lambda i: zlib.crc32(texts[i].encode("utf-8")))[:extra])
        for i in at:
            reads[i] = base + (i in more)
    return reads


def build_lang(pool, lang: str, k: int, target: int, max_draws: int, seed: int, levels: bool = False,
               renew: bool = False) -> dict:
    held = release.Held.of(Language.load(lang))
    splits = {split: common.records(lang, split) for split in ("train", "valid", "probe")}
    have = {t.strip(NL) for texts in splits.values() for t in texts}
    types = data.types(lang)
    per = release.TALK_DRAWS // release.TALK_CHUNKS
    talks = [pool.submit(release.closed, ["talk"], lang, per, [seed + i])
             for i in range(release.TALK_CHUNKS, release.TALK_CHUNKS * k)]
    passes = [pool.submit(one_pass, lang, n, seed) for n in range(1, k)] if renew else []
    stories, _ = release.stories(release.chunks(pool, lang, k * target, max_draws, seed), k * target)
    added = fresh([*stories, *(item for f in talks for item in f.result())], held, have)
    found = {"release_train": len(splits["train"]), "stories": sum(i.type != "talk" for i in added),
             "talks": sum(i.type == "talk" for i in added)}
    release_kinds = [types.get(t.strip(NL), "") for t in splits["train"]]
    counts = Counter(kind for kind in release_kinds if kind in DRAWN) if renew else Counter()
    if renew:
        # each drawn type takes from the passes, in order, up to K - 1 times its release records
        took: Counter = Counter()
        kept = []
        for item in fresh((item for f in passes for item in f.result()),
                        held, have | {item.text.strip(NL) for item in added}):
            if took[item.type] < (k - 1) * counts[item.type]:
                took[item.type] += 1
                kept.append(item)
        added += kept
    texts = [*splits["train"], *(item.text for item in added)]
    kinds = [*release_kinds, *(item.type for item in added)]
    out = folder(common.dataset([lang])["version"], k, renew) / lang
    out.mkdir(parents=True, exist_ok=True)
    release.write_text(out / "train.txt", "\n\n".join(texts) + "\n")
    # a fresh pool's types are a list in the file's order: a map by text would hold every text again
    named = kinds if renew else {t.strip(NL): kind for t, kind in zip(texts, kinds)}
    release.write_text(out / "types.json", json.dumps(named, ensure_ascii=False) + "\n")
    # The release's layers are in records.yaml. Only the extra draws need a sidecar.
    if levels:
        common.write_json(out / "layers.json", [item.layer for item in added])
    found["records"] = len(texts)
    if renew:
        reads = spread(kinds, texts, k, counts)
        common.write_json(out / "reads.json", reads)
        drawn = Counter(kinds)
        found["drawn"] = {kind: {"release": counts[kind], "added": drawn[kind] - counts[kind],
                                 "reads": round(k * counts[kind] / drawn[kind], 3)}
                          for kind in sorted(counts)}
    return found


def ensure(langs: list[str], k: int, *, levels: bool = False, fresh: bool = False) -> dict:
    """The pool for the release on disk and `k`, built where it is missing; its meta."""
    stats = common.stats()
    version = stats["version"]
    where = folder(version, k, fresh)
    meta_path = where / "meta.json"
    meta = common.read_json(meta_path) if meta_path.exists() else {"version": version, "k": k,
                                                                   "languages": {}, "sha256": {}}
    if fresh:
        meta["fresh"] = True
    missing = [lang for lang in langs if lang not in meta["languages"]
               or (levels and f"{lang}/layers.json" not in meta["sha256"])]
    if missing:
        print(f"pool {where.name}: drawing {', '.join(missing)}", flush=True)
        # NSM_POOL_WORKERS caps the drawing processes where memory is short (each holds a generator)
        with ProcessPoolExecutor(max_workers=int(os.environ.get("NSM_POOL_WORKERS", 0)) or None) as pool:
            for lang in missing:
                meta["languages"][lang] = build_lang(pool, lang, k, stats.get("target", 25_000),
                                                     200_000 * k, stats.get("seed", 0), levels, fresh)
                files = ["train.txt", "types.json"]
                if levels:
                    files.append("layers.json")
                if fresh:
                    files.append("reads.json")
                for name in files:
                    meta["sha256"][f"{lang}/{name}"] = common.sha256(where / lang / name)
                print(f"  {lang}: {meta['languages'][lang]}", flush=True)
                common.write_json(meta_path, meta)      # a language done is kept if a later one fails
        common.write_json(meta_path, meta)
    return meta


def records(version: str, k: int, lang: str, fresh: bool = False) -> tuple[list[str], dict[str, str], list[int]]:
    """A pool's train records, in the file's order, their types by text, and each one's reads
    an epoch (all 1 without `fresh`)."""
    where = folder(version, k, fresh) / lang
    text = (where / "train.txt").read_text(encoding="utf-8")
    types = json.loads((where / "types.json").read_text(encoding="utf-8"))
    texts = [r for r in text.rstrip(NL).split("\n\n") if r]
    if isinstance(types, list):
        if len(types) != len(texts):
            raise ValueError(f"{where}: {len(types)} types for {len(texts)} records")
        types = {t.strip(NL): kind for t, kind in zip(texts, types)}
    reads = json.loads((where / "reads.json").read_text(encoding="utf-8")) if fresh else [1] * len(texts)
    if len(reads) != len(texts):
        raise ValueError(f"{where}: {len(reads)} reads for {len(texts)} records")
    return texts, types, reads


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("k", type=int, help="times the release's stories and talks")
    ap.add_argument("--lang", default="en,es,pl,uk")
    ap.add_argument("--fresh", action="store_true", help="and K - 1 fresh passes of the one-pass types")
    a = ap.parse_args()
    meta = ensure(a.lang.split(","), a.k, fresh=a.fresh)
    print(json.dumps(meta["languages"], indent=1))


if __name__ == "__main__":
    main()
