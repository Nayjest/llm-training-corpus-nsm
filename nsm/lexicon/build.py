"""Build the dictionary `words.yaml` — one readable block per word.

A one-off step. Merges the sources (primes, function words, names,
semantic classes, molecules from the LLM) and adds paradigms from VESUM,
keeping one standard form per feature set. After that `words.yaml` is
the source of truth: it can be edited by hand, and VESUM is no longer
needed.

    python -m nsm.lexicon.build --fetch     # download VESUM and build
    python -m nsm.lexicon.build             # build from the local copy

Form features are canonicalized (`gen.pl` → `pl.gen`), so keys are unique.
"""

from __future__ import annotations

import argparse
import bz2
import sys
import urllib.request
from pathlib import Path

from nsm.core import yamlio
from nsm.lexicon.model import CANON, Kind, canon_key, normalize

ROOT = Path(__file__).resolve().parent
VESUM = ROOT / "data" / "vesum.txt.bz2"
SOURCES = ROOT / "sources"
WORDS = ROOT / "words.yaml"
URL = ("https://github.com/brown-uk/dict_uk/releases/download/v6.8.5/"
       "dict_corp_vis.txt.bz2")
# Column order of `sources/molecules.tsv`. `tiny_nsm_ua/lexicon.py` writes
# rows through this same tuple, so the writer and the reader cannot drift.
MOLECULE_COLUMNS = ("word", "layer", "classes", "definition", "example",
                    "rule", "action")

# VESUM tags → our features
TAG_FEATURES = {
    "v_naz": "nom", "v_rod": "gen", "v_dav": "dat", "v_zna": "acc",
    "v_oru": "ins", "v_mis": "loc", "v_kly": "voc",
    "p": "pl", "m": "m", "f": "f", "n": "n",
    "1": "p1", "2": "p2", "3": "p3",
    "past": "past", "pres": "pres", "futr": "fut", "impr": "imp",
    "inf": "inf", "impers": "impers",
}
# non-standard variants: «мя», «оден», «річи», «єсть», «робить» as infinitive
SKIP_TAGS = (":arch", ":rare", ":bad", ":alt", ":short", ":subst", ":slang", ":abbr")


def features_of(tag: str) -> str:
    parts = [TAG_FEATURES[p] for p in tag.split(":") if p in TAG_FEATURES]
    return canon_key(".".join(dict.fromkeys(parts)))


def read_sources() -> dict[str, dict]:
    """Words from all sources, without paradigms: lemma → record."""
    words: dict[str, dict] = {}

    def add(lemma: str, **fields) -> None:
        lemma = normalize(lemma)
        if lemma and lemma not in words:
            words[lemma] = {"lemma": lemma, **fields}

    primes = [line.split("\t") for line
              in (SOURCES / "primes.tsv").read_text(encoding="utf-8").splitlines()[1:]]
    # main exponents first, then allolexes — so that «людина» goes to its
    # own prime, not to the one where it is only a variant
    for prime, uk, _, group in primes:
        if " " not in uk:
            add(uk, kind=Kind.PRIME.value, prime=prime, group=group)
    for prime, uk, allolexes, group in primes:
        for word in (a for a in allolexes.split("; ") if a and " " not in a):
            add(word, kind=Kind.PRIME.value, prime=prime, group=group)

    for name, kind in (("function.txt", Kind.FUNCTION), ("names.txt", Kind.NAME)):
        for line in (SOURCES / name).read_text(encoding="utf-8").splitlines():
            for word in line.split("#")[0].split():
                add(word, kind=kind.value)

    for line in (SOURCES / "molecules.tsv").read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or line.startswith("word\t") or not line.strip():
            continue
        cells = line.split("\t")
        if len(cells) != len(MOLECULE_COLUMNS):
            raise SystemExit(f"molecules.tsv: {len(cells)} columns instead of "
                             f"{len(MOLECULE_COLUMNS)}: {line[:60]}")
        row = dict(zip(MOLECULE_COLUMNS, cells))
        add(row["word"], kind=Kind.MOLECULE.value, layer=int(row["layer"]),
            classes=[c.strip() for c in row["classes"].split(",") if c.strip()],
            definition=row["definition"], example=row["example"],
            rule=row["rule"], action=row["action"])

    for line in (SOURCES / "classes.tsv").read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or line.startswith("lemma\t") or not line.strip():
            continue
        lemma, classes = line.split("\t")[:2]
        if record := words.get(normalize(lemma)):
            record["classes"] = [c.strip() for c in classes.split(",") if c.strip()]
    return words


def better(candidate: str, current: str) -> bool:
    """Whether `candidate` is more natural than the form already taken.

    VESUM lists equal variants in arbitrary order, and the shortest is
    often archaic: «рухавсь» vs «рухався», «цім» vs «цьому».
    """
    for old_end, new_end in (("всь", "вся"), ("ім", "ому")):
        if current.endswith(old_end) and candidate.endswith(new_end):
            return True
    return False


def read_paradigms(source: Path, lemmas: set[str],
                   seen: dict[str, set[str]] | None = None) -> dict[str, dict[str, str]]:
    """lemma → {features: form}; the first standard form per feature set.

    `seen` collects ALL forms of a lemma. Generation needs one form per
    feature set, but the closure check needs them all: «його» and «нього»
    share one slot, and without the second a text with a preposition
    fails.
    """
    seen = {} if seen is None else seen
    paradigms: dict[str, dict[str, str]] = {}
    lemma, keep = None, False
    with bz2.open(source, "rt", encoding="utf-8") as handle:
        for raw in handle:
            body = raw.split("#")[0].rstrip()
            if not body:
                continue
            indented, parts = body[0] in " \t", body.split()
            if len(parts) < 2:
                continue
            form, tag = normalize(parts[0]), parts[1]
            if not indented:
                lemma, keep = form, form in lemmas
            if not (keep and lemma) or any(s in tag for s in SKIP_TAGS):
                continue
            slot = paradigms.setdefault(lemma, {})
            key = features_of(tag) or "base"
            if key not in slot or better(form, slot[key]):
                slot[key] = form
            seen.setdefault(lemma, set()).add(form)
    return paradigms


def sort_forms(forms: dict[str, str]) -> dict[str, str]:
    def rank(key: str) -> tuple:
        return tuple(CANON.index(p) if p in CANON else len(CANON)
                     for p in key.split("."))
    return {k: forms[k] for k in sorted(forms, key=rank)}


def build(out: Path = WORDS, fetch: bool = False) -> list[dict]:
    """Sources + VESUM → `out`; returns the records written."""
    if fetch or not VESUM.exists():
        VESUM.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, VESUM)

    words = read_sources()
    seen: dict[str, set[str]] = {}
    paradigms = read_paradigms(VESUM, set(words), seen)

    # an allolex that turns out to be a form of another word («люди» from
    # «людина») does not become an entry of its own
    all_forms = {f for slot in paradigms.values() for f in slot.values()}
    records = []
    for lemma, record in sorted(words.items()):
        forms = sort_forms(paradigms.get(lemma, {}))
        if not forms and lemma in all_forms:
            continue
        if forms:
            record["forms"] = forms
            extra = sorted(seen.get(lemma, set()) - set(forms.values()))
            if extra:
                record["also"] = extra      # forms for recognition only
        records.append(record)

    out.write_text(yamlio.dumps(records), encoding="utf-8")
    return records


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fetch", action="store_true", help="download VESUM")
    ap.add_argument("--out", type=Path, default=WORDS)
    a = ap.parse_args()

    records = build(a.out, a.fetch)
    without = [r["lemma"] for r in records if "forms" not in r]
    print(f"{len(records)} words, {sum(len(r.get('forms', ())) for r in records)} forms "
          f"→ {a.out}")
    if without:
        print(f"no paradigm ({len(without)}): {', '.join(without)}")


if __name__ == "__main__":
    main()
