"""Збірка словника `words.yaml` — один читабельний блок на слово.

Разовий крок. Зводить до купи джерела (примітиви, службові слова,
імена, семантичні класи, молекули від LLM) і додає парадигми з VESUM,
лишаючи по одній нормативній формі на кожен набір ознак. Далі
`words.yaml` — джерело істини: його можна правити руками, а VESUM
більше не потрібен.

    python nsm_ua/build_words.py --fetch     # завантажити VESUM і зібрати
    python nsm_ua/build_words.py             # зібрати з наявного

Ознаки форм канонізуються (`gen.pl` → `pl.gen`), тож ключ однозначний.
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

# теги VESUM → наші ознаки
TAG_FEATURES = {
    "v_naz": "nom", "v_rod": "gen", "v_dav": "dat", "v_zna": "acc",
    "v_oru": "ins", "v_mis": "loc", "v_kly": "voc",
    "p": "pl", "m": "m", "f": "f", "n": "n",
    "1": "p1", "2": "p2", "3": "p3",
    "past": "past", "pres": "pres", "futr": "fut", "impr": "imp",
    "inf": "inf", "impers": "impers",
}
# ненормативні варіанти: «мя», «оден», «річи», «єсть», «робить» як інфінітив
SKIP_TAGS = (":arch", ":rare", ":bad", ":alt", ":short", ":subst", ":slang", ":abbr")


def features_of(tag: str) -> str:
    parts = [TAG_FEATURES[p] for p in tag.split(":") if p in TAG_FEATURES]
    return canon_key(".".join(dict.fromkeys(parts)))


def read_sources() -> dict[str, dict]:
    """Слова з усіх джерел, без парадигм: лема → запис."""
    words: dict[str, dict] = {}

    def add(lemma: str, **fields) -> None:
        lemma = normalize(lemma)
        if lemma and lemma not in words:
            words[lemma] = {"lemma": lemma, **fields}

    primes = [line.split("\t") for line
              in (SOURCES / "primes.tsv").read_text(encoding="utf-8").splitlines()[1:]]
    # спершу головні експоненти, потім алолекси — щоб «людина» дісталась
    # своєму примітиву, а не тому, де вона лише варіант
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
        word, layer, classes, definition, example, rule, action = line.split("\t")
        add(word, kind=Kind.MOLECULE.value, layer=int(layer),
            classes=[c.strip() for c in classes.split(",") if c.strip()],
            definition=definition, example=example, rule=rule, action=action)

    for line in (SOURCES / "classes.tsv").read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or line.startswith("lemma\t") or not line.strip():
            continue
        lemma, classes = line.split("\t")[:2]
        if record := words.get(normalize(lemma)):
            record["classes"] = [c.strip() for c in classes.split(",") if c.strip()]
    return words


def better(candidate: str, current: str) -> bool:
    """Чи `candidate` природніший за вже взяту форму.

    VESUM дає рівноправні варіанти в довільному порядку, і найкоротший
    часто застарілий: «рухавсь» проти «рухався», «цім» проти «цьому».
    """
    for old_end, new_end in (("всь", "вся"), ("ім", "ому")):
        if current.endswith(old_end) and candidate.endswith(new_end):
            return True
    return False


def read_paradigms(source: Path, lemmas: set[str],
                   seen: dict[str, set[str]] | None = None) -> dict[str, dict[str, str]]:
    """лема → {ознаки: форма}; перша нормативна форма на кожен набір ознак.

    `seen` збирає ВСІ форми леми. Для породження потрібна одна форма на
    набір ознак, але для перевірки замкненості — усі: «його» і «нього»
    ділять один слот, і без другої текст із прийменником не пройде.
    """
    seen = {} if seen is None else seen
    paradigms: dict[str, dict[str, str]] = {}
    seen: dict[str, set[str]] = {}          # усі форми, зокрема невибрані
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


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fetch", action="store_true", help="завантажити VESUM")
    ap.add_argument("--out", type=Path, default=WORDS)
    a = ap.parse_args()

    if a.fetch or not VESUM.exists():
        VESUM.parent.mkdir(parents=True, exist_ok=True)
        print(f"завантаження {URL}")
        urllib.request.urlretrieve(URL, VESUM)

    words = read_sources()
    seen: dict[str, set[str]] = {}
    paradigms = read_paradigms(VESUM, set(words), seen)

    # алолекс, що виявився формою іншого слова («люди» від «людина»),
    # окремою статтею не стає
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
                record["also"] = extra      # форми лише для розпізнавання
        records.append(record)

    a.out.write_text(yamlio.dumps(records), encoding="utf-8")
    without = [r["lemma"] for r in records if "forms" not in r]
    print(f"{len(records)} слів, {sum(len(r.get('forms', ())) for r in records)} форм "
          f"→ {a.out}")
    if without:
        print(f"без парадигми ({len(without)}): {', '.join(without)}")


if __name__ == "__main__":
    main()
