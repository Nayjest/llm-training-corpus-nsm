"""Why no model answers with a held-out name: the person, or the name?

    python -m training.swap_names [<run> ...] [--hub]

The probe records that hold a held-out name are scored twice: as they
are, and with the name swapped for one `train` shows that the record
does not hold. If the answers that are the name come right after the
swap, the model knew who it was and only cannot write a name it never
saw. English and Spanish only: names there do not decline, so the swap
leaves the text as grammatical as it was.

Without runs, every finished run. Written to
`runs/<run>/eval/d<version>/swap_names.json`; `training.report` makes
the table.
"""

from __future__ import annotations

import argparse
import re

from training import data, evaluate, report, tokenizer
from training.ask import Model
from training.common import records, write_json

LANGS = ("en", "es")
# For each held-out name, names train shows, of the same sex, in order of preference.
SWAP = {
    "Robert": ("David", "Michael", "James", "Thomas"),
    "Emma": ("Anna", "Kate", "Sarah", "Julia"),
    "Pablo": ("José", "Manuel", "Andrés", "Pedro"),
    "Carmen": ("Marta", "Laura", "Elena", "Sara"),
}
LANG_OF = {"Robert": "en", "Emma": "en", "Pablo": "es", "Carmen": "es"}


def word(name: str) -> re.Pattern:
    return re.compile(rf"\b{name}\b")


def swapped(text: str) -> str:
    for held, names in SWAP.items():
        if word(held).search(text):
            text = word(held).sub(next(n for n in names if not word(n).search(text)), text)
    return text


def check() -> None:
    """Every name swapped in is one train shows; every held name is not."""
    for held, names in SWAP.items():
        lang = LANG_OF[held]
        train = "\n".join(records(lang, "train"))
        if word(held).search(train):
            raise SystemExit(f"{held} is in {lang} train: it is not held out")
        for name in names:
            if not word(name).search(train):
                raise SystemExit(f"{name} is not in {lang} train")


def encoded(tok, lang: str, texts: list[str], places: list[int]) -> list[data.Record]:
    """data.encode on these texts, each keeping its place in probe."""
    real = data.records
    data.records = lambda *_: texts
    try:
        recs = data.encode(tok, lang, "probe")
    finally:
        data.records = real
    for rec, i in zip(recs, places):
        rec.index = i
    return recs


def score(run: str, hub: bool) -> dict:
    info = report.read_json(report.RUNS / run / "run.json")
    tok = tokenizer.load(info["tokenizer"]["name"])
    model = Model.load(run, hub=hub)
    version = info["dataset"]["version"]
    groups = report.probe_groups(version)
    found = {}
    for lang in LANGS:
        texts = records(lang, "probe", version)
        places = [i for i in range(len(texts)) if groups[(lang, i)][0] == "name"]
        for how in ("held", "swapped"):
            chosen = [swapped(texts[i]) if how == "swapped" else texts[i] for i in places]
            recs = data.fitting(encoded(tok, lang, chosen, places), info["config"]["model"]["context"])
            scored = evaluate.score(model.model, recs, model.eos)
            for rec, (_, ok, _) in zip(recs, scored):
                lines, names = texts[rec.index].split("\n"), groups[(lang, rec.index)][1]
                for first, last, number in rec.answers:
                    part = "name" if names(lines[number]) else "other"
                    right, total = found.get(f"{lang}/{how}/{part}", (0, 0))
                    found[f"{lang}/{how}/{part}"] = (right + bool(ok[first:last].all()), total + 1)
    return {k: {"right": r, "total": n} for k, (r, n) in sorted(found.items())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--hub", action="store_true", help="load the weights from the Hugging Face Hub")
    args = ap.parse_args()
    check()
    for run in args.runs or [r["id"] for r in report.runs()]:
        info = report.read_json(report.RUNS / run / "run.json")
        result = score(run, args.hub)
        write_json(report.RUNS / run / "eval" / f"d{info['dataset']['version']}" / "swap_names.json",
                   {"langs": list(LANGS), "swap": SWAP, "answers": result})
        print(run, {k: f"{v['right']}/{v['total']}" for k, v in result.items()})


if __name__ == "__main__":
    main()
