"""English and Spanish first names and surnames, with counts and checked spelling.

    python -I names_en_es.py <web dir>

English: US Census 1990 first names, 2010 surnames; spelling from
English Wiktionary's name categories (the census drops apostrophes and
case). Spanish: INE names and first surnames; spelling (accents) from
Spanish Wiktionary's categories (INE writes upper case, no accents).
A name with no checked spelling is dropped.
"""
import csv
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import openpyxl
import xlrd

sys.stdout.reconfigure(encoding="utf-8")
WEB = Path(sys.argv[1])


def key(s):
    """Upper case, letters only, accents off but ñ kept: how the sources write a name."""
    s = unicodedata.normalize("NFD", s.replace("ñ", "\0").replace("Ñ", "\0"))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").replace("\0", "Ñ")
    return "".join(c for c in s.upper() if c.isalpha() or c == "Ñ")


def spellings(files):
    out = defaultdict(set)
    for f in files:
        for t in json.load(open(WEB / "wikt" / f, encoding="utf-8")):
            if " " in t or not t[:1].isupper():
                continue
            out[key(t)].add(t)
    return out


def one(cands):
    """The spelling to use, or None when the sources disagree. Where
    Wiktionary has a name with and without its accent (García, Garcia),
    the accented one is Spanish spelling; the other is how it is written
    elsewhere."""
    cands = {c for c in cands if not c.isupper() and c.isalpha()}
    if len(cands) == 1:
        return next(iter(cands))
    accented = {c for c in cands if not c.isascii()}
    return next(iter(accented)) if len(accented) == 1 else None


PARTICLES = ("MAC", "DELA", "DELOS", "DEL", "DE", "DI", "LA", "LE", "VAN", "VON", "ST", "SAN")


def english():
    """Census names in upper case, made title case. A surname whose case
    the census hides is left out: O'Brien is OBRIEN and MacDonald is
    MACDONALD, so an O, a Mac or a particle before another surname is
    dropped; Mc is always McX."""
    share = {}
    for g, f in (("m", "dist.male.first"), ("f", "dist.female.first")):
        for line in open(WEB / "en" / f, encoding="utf-8"):
            name, pct = line.split()[:2]
            share.setdefault(name, {})[g] = float(pct)
    first = {"m": {}, "f": {}}
    for name, s in share.items():
        g = max(s, key=s.get)
        other = "f" if g == "m" else "m"
        if s.get(other, 0) > s[g] / 9:            # used for both sexes: left out
            continue
        first[g][name.title()] = s[g]
    rows = list(csv.DictReader(open(WEB / "en" / "census2010" / "Names_2010Census.csv", encoding="utf-8")))
    known = {r["name"] for r in rows} | set(share)
    last = {}
    for r in rows:
        n = r["name"]
        if n == "ALL OTHER NAMES" or not n.isalpha():
            continue
        if n.startswith("O") and n[1:] in known:
            continue
        if any(n.startswith(p) and n[len(p):] in known for p in PARTICLES):
            continue
        sp = "Mc" + n[2:].title() if n.startswith("MC") and len(n) > 3 else n.title()
        last.setdefault(sp, int(r["count"]))
    return first, last


def spanish():
    spell_m = spellings(["es_wikt_m.json"])
    spell_f = spellings(["es_wikt_f.json"])
    wb = openpyxl.load_workbook(WEB / "es" / "nombres_por_edad_media.xlsx", read_only=True)
    first = {}
    for ws, g, spell in zip(wb.worksheets, "mf", (spell_m, spell_f)):
        keep = {}
        for r in ws.iter_rows(min_row=8, values_only=True):
            if not r[1] or " " in str(r[1]):
                continue
            sp = one(spell[key(str(r[1]))])
            if sp:
                keep.setdefault(sp, int(r[2]))
        first[g] = keep
    spell = spellings(["es_wikt_surnames.json"])
    last = {}
    b = xlrd.open_workbook(WEB / "es" / "apellidos_frecuencia.xls")
    for sh in b.sheets():
        for i in range(5, sh.nrows):
            r = sh.row_values(i)
            if not r[1] or not isinstance(r[2], float) or " " in r[1]:
                continue
            sp = one(spell[key(r[1])])
            if sp:
                last.setdefault(sp, int(r[2]))
    return first, last


for lang, build in (("en", english), ("es", spanish)):
    first, last = build()
    print(lang, "first names", {g: len(v) for g, v in first.items()}, "surnames", len(last))
    top = {g: sorted(v, key=lambda n: -v[n])[:20] for g, v in first.items()}
    print("  top first:", top)
    print("  top surnames:", sorted(last, key=lambda n: -last[n])[:30])
    (WEB / "out").mkdir(exist_ok=True)
    (WEB / "out" / f"{lang}.json").write_text(json.dumps({"first": first, "last": last}, ensure_ascii=False), "utf-8")
