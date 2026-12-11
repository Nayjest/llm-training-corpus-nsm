"""Polish first names and surnames: PESEL counts, case forms from SGJP.

    python -I names_pl.py <web dir> <repo dir>
"""
import csv
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import openpyxl

sys.stdout.reconfigure(encoding="utf-8")
WEB, REPO = Path(sys.argv[1]), Path(sys.argv[2])
CASES = ("nom", "gen", "dat", "acc", "inst", "loc", "voc")


def sgjp():
    """(kind, lemma, gender) -> case -> [forms], for names and surnames, singular."""
    out = defaultdict(lambda: defaultdict(list))
    for line in gzip.open(WEB / "pl" / "sgjp.tab.gz", "rt", encoding="utf-8"):
        if line.startswith("#") or "\t" not in line:
            continue
        cols = line.rstrip("\n").split("\t")
        if len(cols) < 4:
            continue
        form, lemma, tag, qual = cols[0], cols[1], cols[2], cols[3]
        quals = set(qual.split("|"))
        kind = "first" if "imię" in quals else "last" if "nazwisko" in quals else None
        if kind is None:
            continue
        t = tag.split(":")
        if t[0] not in ("subst", "adj") or len(t) < 4:
            continue
        if t[0] == "subst":
            number, cases, gender = t[1], t[2], t[3]
        else:                       # adj:sg:nom.voc:m1.m2.m3:pos
            number, cases, gender = t[1], t[2], t[3]
        if "sg" not in number.split("."):
            continue
        base = lemma.split(":")[0]
        for g in gender.split("."):
            g = "m" if g == "m1" else "f" if g == "f" else None
            if g is None:
                continue
            for c in cases.split("."):
                if c in CASES and form not in out[(kind, base, g)][c]:
                    out[(kind, base, g)][c].append(form)
    return out


def counts(path, sheet=False):
    if sheet:
        ws = openpyxl.load_workbook(path, read_only=True).worksheets[0]
        rows = list(ws.iter_rows(min_row=2, values_only=True))
    else:
        rows = list(csv.reader(open(path, encoding="utf-8-sig")))[1:]
    return {str(r[0]).strip(): int(r[1]) for r in rows if r and r[0]}


def title(s):
    return "-".join(p[:1] + p[1:].lower() for p in s.split("-"))


def main():
    S = sgjp()
    print("SGJP paradigms:", len(S))
    first = {}
    for g, f in (("m", "imiona_m.csv"), ("f", "imiona_f.csv")):
        c = counts(WEB / "pl" / f)
        keep = {}
        for name, n in sorted(c.items(), key=lambda kv: -kv[1]):
            t = title(name)
            p = S.get(("first", t, g))
            if p and all(p.get(k) for k in CASES):
                keep[t] = {"count": n, "forms": {k: p[k] for k in CASES}}
        first[g] = keep
        print(g, "PESEL first names", len(c), "with SGJP forms", len(keep),
              "of which >=100 bearers", sum(1 for v in keep.values() if v["count"] >= 100))
    last = {}
    for g, f in (("m", "nazwiska_m.xlsx"), ("f", "nazwiska_f.xlsx")):
        c = counts(WEB / "pl" / f, sheet=True)
        last[g] = c
        print(g, "PESEL surnames", len(c))
    # A family name: the man's lemma, with the woman's form of it.
    pairs = {}
    for name, n in sorted(last["m"].items(), key=lambda kv: -kv[1]):
        t = title(name)
        pm = S.get(("last", t, "m"))
        if not pm or not all(pm.get(k) for k in CASES):
            continue
        # Kowalski's wife is Kowalska, a lemma of her own in SGJP; its
        # «Kowalski:Sf» is the undeclined form, not hers
        adjective = t.endswith(("ski", "cki", "dzki"))
        fem = t[:-1] + "a" if adjective else t
        pf = S.get(("last", fem, "f"))
        if pf is None or pf["nom"][0] != fem:
            continue
        if not all(pf.get(k) for k in CASES):
            continue
        nf = last["f"].get(fem.upper(), 0)
        pairs[t] = {"count": n + nf, "m": {k: pm[k] for k in CASES}, "f": {k: pf[k] for k in CASES}}
    print("surname pairs with SGJP forms", len(pairs), ">=100 bearers", sum(1 for v in pairs.values() if v["count"] >= 100))

    # The checked-in names must come out the same.
    text = (REPO / "nsm" / "langs" / "pl" / "names.yaml").read_text("utf-8")
    keys = {"gen": "gen", "dat": "dat", "obj": "acc", "ins": "inst", "voc": "voc"}
    blocks = re.findall(r"- name: (\S+)\n  gender: (\w)\n(?:  held_out: true\n)?  forms:\n((?:    \w+: .+\n)+)", text)
    same = 0
    for name, g, body in blocks:
        mine = dict(re.findall(r"    (\w+): (.+)", body))
        v = first[g].get(name)
        if v is None:
            print("  not found:", name, g)
            continue
        diffs = [(k, mine[k], v["forms"][keys[k]]) for k in keys if k in mine and mine[k] != v["forms"][keys[k]][0]]
        if diffs:
            print("  differs:", name, diffs)
        else:
            same += 1
    print("checked-in names the same:", same, "of", len(blocks))
    (WEB / "out").mkdir(exist_ok=True)
    (WEB / "out" / "pl.json").write_text(json.dumps({"first": first, "pairs": pairs}, ensure_ascii=False), "utf-8")


main()
