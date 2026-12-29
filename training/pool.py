"""A larger train split than the release's, for runs that read fresh records instead of
the same ones again (`[data] pool = K` in a config):

    python -m training.pool 5                  # builds training/pools/d<version>-x5/

Only stories and talks are drawn anew: the release's one-pass types (arithmetic, meaning,
known, hello, followup and the rest of `ONE_PASS`) and the Ukrainian dictionary records
give the same texts with any seed (a second pass of the one-pass types gives 2,050 new
arithmetic texts of 25,444 and nothing else), so they are the release's, and a run reads
them `K` times an epoch (`FIXED`): each of them comes as often as in a run on the release,
while a story comes about `K` times less often.

The pool is the release's train split, then the new records: `K` times the release's
`--stories` target of unique stories, drawn in the release's own chunks (its first
stories are the release's), and `K` times its talks, in seeds past the release's. A new
record goes in only where the release itself would put it in train (`split_of`, so a
record valid or probe would hold stays out), and never with a text of the release's
valid or probe. Same version, same `K`, same bytes, on any machine.

Per language, in `training/pools/d<version>-x<K>/<lang>/`: `train.txt` (records
separated by a blank line, as the release's) and `types.json` (each record's type, by
text). When the curriculum needs levels, `layers.json` holds the layers
of the extra draws in order. `meta.json` holds the counts and the sha256
of every file.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from nsm import release
from nsm.core.realize import Language
from training import common, data

POOLS = common.REPO / "training" / "pools"
FIXED = frozenset({*release.ONE_PASS, *release.UK_EXTRA})   # the same texts with any seed
NL = "\n"


def folder(version: str, k: int) -> Path:
    return POOLS / f"d{version}-x{k}"


def fresh(items, held, release_texts: set[str]) -> list:
    """The drawn records a pool adds: each text once, where the release would put it
    in train, and none the release has (its train is in the pool already; its valid
    and probe must stay out)."""
    return [item for item in release.unique(items)
            if release.split_of(item, held) == "train" and item.text.strip(NL) not in release_texts]


def build_lang(pool, lang: str, k: int, target: int, max_draws: int, seed: int, levels: bool = False) -> dict:
    held = release.Held.of(Language.load(lang))
    splits = {split: common.records(lang, split) for split in ("train", "valid", "probe")}
    have = {t.strip(NL) for texts in splits.values() for t in texts}
    types = data.types(lang)
    per = release.TALK_DRAWS // release.TALK_CHUNKS
    talks = [pool.submit(release.closed, ["talk"], lang, per, [seed + i])
             for i in range(release.TALK_CHUNKS, release.TALK_CHUNKS * k)]
    stories, _ = release.stories(release.chunks(pool, lang, k * target, max_draws, seed), k * target)
    added = fresh([*stories, *(item for f in talks for item in f.result())], held, have)
    texts = [*splits["train"], *(item.text for item in added)]
    kinds = {**{t.strip(NL): types.get(t.strip(NL), "") for t in splits["train"]},
             **{item.text.strip(NL): item.type for item in added}}
    out = folder(common.dataset([lang])["version"], k) / lang
    out.mkdir(parents=True, exist_ok=True)
    release.write_text(out / "train.txt", "\n\n".join(texts) + "\n")
    release.write_text(out / "types.json", json.dumps(kinds, ensure_ascii=False) + "\n")
    # The release's layers are in records.yaml. Only the extra draws need a sidecar.
    if levels:
        common.write_json(out / "layers.json", [item.layer for item in added])
    return {"release_train": len(splits["train"]), "stories": sum(i.type != "talk" for i in added),
            "talks": sum(i.type == "talk" for i in added), "records": len(texts)}


def _one_pass(lang: str, seed: int, held: bool = False) -> list:
    """The release's one-pass records of a language with their marks, in a worker."""
    from nsm.__main__ import build
    return build(list(release.ONE_PASS), lang, 0, 99, seed, loaded=release.loaded(lang, held), marks=True)


def draw_marks(pool, lang: str, k: int, target: int, max_draws: int, seed: int) -> list:
    """Every record a pool's train can hold, drawn again with its marks
    (nsm Item.marks): the stories as `build_lang` draws them (the release's
    first), the release's talks and the pool's, the one-pass records.
    The Ukrainian dictionary records are left out."""
    wave = -(-k * target * 6 // (5 * release.CHUNK))
    calls = ((["stories"], lang, release.CHUNK, [seed + draws], False, 0, True)
             for draws in range(0, max_draws, release.CHUNK))
    one = pool.submit(_one_pass, lang, seed)
    per = release.TALK_DRAWS // release.TALK_CHUNKS
    talks = [pool.submit(release.closed, ["talk"], lang, per, [seed + i], False, 0, True)
             for i in range(release.TALK_CHUNKS * k)]
    stories, _ = release.stories(release.in_order(pool, calls, wave), k * target)
    return [*stories, *(item for f in talks for item in f.result()), *one.result()]


def ensure_marks(langs: list[str], k: int, meta: dict) -> None:
    """Each language's `marks.json.gz`, drawn where it is missing: the
    marks of the pool's train records, by text (training/targets.py)."""
    from training import targets
    stats = common.stats()
    where = folder(stats["version"], k)
    missing = [lang for lang in langs if f"{lang}/marks.json.gz" not in meta["sha256"]]
    if not missing:
        return
    print(f"pool d{stats['version']}-x{k}: drawing the marks of {', '.join(missing)}", flush=True)
    with ProcessPoolExecutor() as ex:
        for lang in missing:
            texts = {t.strip(NL) for t in records(stats["version"], k, lang)[0]}
            items = [i for i in draw_marks(ex, lang, k, stats.get("target", 25_000), 200_000 * k,
                                           stats.get("seed", 0)) if i.text.strip(NL) in texts]
            seen = {i.text.strip(NL) for i in items if i.marks}
            counts = targets.write(where / lang / "marks.json.gz", items)
            meta.setdefault("marks", {})[lang] = {"records": len(texts), "marked": len(seen), "marks": counts}
            meta["sha256"][f"{lang}/marks.json.gz"] = common.sha256(where / lang / "marks.json.gz")
            print(f"  {lang}: {len(seen):,} of {len(texts):,} records marked, {counts}", flush=True)
    common.write_json(where / "meta.json", meta)


def ensure(langs: list[str], k: int, *, levels: bool = False, marks: bool = False) -> dict:
    """The pool for the release on disk and `k`, built where it is missing; its meta.
    With `marks`, each language's marks too (`ensure_marks`)."""
    stats = common.stats()
    version = stats["version"]
    where = folder(version, k)
    meta_path = where / "meta.json"
    meta = common.read_json(meta_path) if meta_path.exists() else {"version": version, "k": k,
                                                                   "languages": {}, "sha256": {}}
    missing = [lang for lang in langs if lang not in meta["languages"]
               or (levels and f"{lang}/layers.json" not in meta["sha256"])]
    if missing:
        print(f"pool d{version}-x{k}: drawing {', '.join(missing)}", flush=True)
        with ProcessPoolExecutor() as pool:
            for lang in missing:
                meta["languages"][lang] = build_lang(pool, lang, k, stats.get("target", 25_000),
                                                     200_000 * k, stats.get("seed", 0), levels)
                files = ["train.txt", "types.json"]
                if levels:
                    files.append("layers.json")
                for name in files:
                    meta["sha256"][f"{lang}/{name}"] = common.sha256(where / lang / name)
                print(f"  {lang}: {meta['languages'][lang]}", flush=True)
        common.write_json(meta_path, meta)
    if marks:
        ensure_marks(langs, k, meta)
    return meta


def records(version: str, k: int, lang: str) -> tuple[list[str], dict[str, str]]:
    """A pool's train records, in the file's order, and their types by text."""
    where = folder(version, k) / lang
    text = (where / "train.txt").read_text(encoding="utf-8")
    types = json.loads((where / "types.json").read_text(encoding="utf-8"))
    return [r for r in text.rstrip(NL).split("\n\n") if r], types


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("k", type=int, help="times the release's stories and talks")
    ap.add_argument("--lang", default="en,es,pl,uk")
    ap.add_argument("--marks", action="store_true", help="and the marks of its records (training/targets.py)")
    a = ap.parse_args()
    meta = ensure(a.lang.split(","), a.k, marks=a.marks)
    print(json.dumps(meta["languages"], indent=1))


if __name__ == "__main__":
    main()
