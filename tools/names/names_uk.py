"""Ukrainian first names and surnames with their singular case forms, from VESUM.

    python -I names_uk.py <web dir> <repo dir>

Writes <web dir>/out/uk.json and prints the checks.
"""
import bz2
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
WEB, REPO = Path(sys.argv[1]), Path(sys.argv[2])
CASES = {"v_naz": "nom", "v_rod": "gen", "v_dav": "dat", "v_zna": "acc", "v_oru": "ins", "v_mis": "loc", "v_kly": "voc"}
SKIP = {"up19", "up92", "bad", "alt", "abbr", "slang", "arch", "vulg", "inanim", "rare", "obsc", "subst", "coll"}


def entries():
    """Each name's paradigm, yielded once all its forms are read."""
    cur = None
    for line in bz2.open(WEB / "uk" / "dict_corp_vis.txt.bz2", "rt", encoding="utf-8"):
        parts = line.split("#")[0].split()
        if len(parts) != 2:
            continue
        form, tags = parts
        if line.startswith(" "):
            if cur is not None:
                cur["forms"].append((form, tags.split(":")))
            continue
        if cur is not None:
            yield cur
        t = tags.split(":")
        cur = {"lemma": form, "tags": t, "forms": [(form, t)]} if "prop" in t and ("fname" in t or "lname" in t) else None
    if cur is not None:
        yield cur


def singular(e):
    """The first form of each case, up to where the plural starts."""
    out = {}
    for i, (form, t) in enumerate(e["forms"]):
        case = next((CASES[x] for x in t if x in CASES), None)
        if case == "nom" and i > 0:
            break
        out.setdefault(case, form)
    return out


def main():
    first = {"m": {}, "f": {}}
    last = {"m": {}, "f": {}}
    dropped = Counter()
    for e in entries():
        t = e["tags"]
        gender = t[2]
        if gender not in ("m", "f"):
            dropped["gender " + gender] += 1
            continue
        bad = SKIP & set(t)
        if bad:
            dropped[",".join(sorted(bad))] += 1
            continue
        forms = singular(e)
        if set(forms) != set(CASES.values()):
            dropped["missing cases"] += 1
            continue
        pool = first if "fname" in t else last
        if e["lemma"] in pool[gender]:
            dropped["second paradigm"] += 1   # keep the first one VESUM lists
            continue
        pool[gender][e["lemma"]] = forms
    print("dropped:", dict(dropped))
    print("first names:", {g: len(v) for g, v in first.items()}, "surname paradigms:", {g: len(v) for g, v in last.items()})

    # The checked-in names must come out the same.
    import re
    text = (REPO / "nsm" / "langs" / "uk" / "names.yaml").read_text("utf-8")
    keys = {"gen": "gen", "dat": "dat", "obj": "acc", "ins": "ins", "voc": "voc"}
    blocks = re.findall(r"- name: (\S+)\n  gender: (\w)\n(?:  held_out: true\n)?  forms:\n((?:    \w+: .+\n)+)", text)
    same = differ = 0
    for name, g, body in blocks:
        mine = dict(re.findall(r"    (\w+): (.+)", body))
        v = first[g].get(name)
        if v is None:
            print("  not in VESUM:", name, g)
            continue
        diffs = [(k, mine[k], v[keys[k]]) for k in keys if k in mine and mine[k] != v[keys[k]]]
        if diffs:
            differ += 1
            print("  differs:", name, diffs)
        else:
            same += 1
    print(f"checked-in names: {same} the same, {differ} differ")

    # Pair the surnames: a man's and a woman's form of one family name.
    pairs = {}
    for m, mf in last["m"].items():
        if m.endswith(("ський", "цький", "зький")):
            f = m[:-2] + "а"
        elif m.endswith("ий"):
            f = m[:-2] + "а"
        elif m.endswith("ій") and m[:-2] + "я" in last["f"]:
            f = m[:-2] + "я"
        else:
            f = m
        if f in last["f"]:
            pairs[m] = {"m": mf, "f": last["f"][f]}
    print("surname pairs:", len(pairs))
    out = {"first": first, "pairs": pairs}
    (WEB / "out").mkdir(exist_ok=True)
    (WEB / "out" / "uk.json").write_text(json.dumps(out, ensure_ascii=False), "utf-8")


main()
