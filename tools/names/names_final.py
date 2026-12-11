"""Put the four languages' lists through the same checks and write them out.

    python -I names_final.py <web dir> <repo dir>

A name or surname is left out when:
- any of its forms is a word the language's train text writes in lower
  case (Rose, Brown, Віра, Kowal): the validator and the held-out
  patterns would take the word for the person;
(A form of one that is another's nominative, as pl Jan's gen Jana or uk
Олександр's gen Олександра, is kept but listed in `clashes`: two such
people must not meet in one record, and neither may be held out.)
- it is shorter than three letters, or has anything but letters, a
  hyphen or an apostrophe;
- it is a vulgar word (uk: VESUM's vulg/obsc tags; pl: a short list of stems).
Writes <web dir>/final/<lang>.json and prints counts and samples.
"""
import bz2
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
WEB, REPO = Path(sys.argv[1]), Path(sys.argv[2])
LETTERS = re.compile(r"^[^\W\d_]+(?:[-'’][^\W\d_]+)*$")
PL_VULGAR = ("kurw", "chuj", "huj", "pizd", "jeb", "kutas", "dup", "gówn", "pierd", "sracz", "cip", "fiut", "zasra")


def lower_words(lang):
    text = (REPO / "datasets" / lang / "train.txt").read_text("utf-8")
    return {w for w in re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)?", text) if w.islower()}


def uk_vulgar():
    out = set()
    for line in bz2.open(WEB / "uk" / "dict_corp_vis.txt.bz2", "rt", encoding="utf-8"):
        parts = line.split("#")[0].split()
        if len(parts) == 2 and ("vulg" in parts[1] or "obsc" in parts[1]):
            out.add(parts[0].lower())
    return out


def person(name, gender, forms):
    return {"name": name, "gender": gender, "forms": forms}


def load(lang):
    """[(kind, gender or '', name, count, {key: form})] in a common shape:
    keys nom gen dat acc ins voc (a language without a case gives its nominative)."""
    d = json.loads((WEB / "out" / f"{lang}.json").read_text("utf-8"))
    rows = []
    if lang == "uk":
        src = json.loads((WEB / "uk" / "uk_first_sources.json").read_text("utf-8"))
        attested = {"m": set(src["male_wiki"]) | set(src["wd"]), "f": set(src["female_wiki"]) | set(src["wd"])}
        for g, names in d["first"].items():
            for n, f in names.items():
                rows.append(("first", g, n, src["wd"].get(n, 0) + (1 if n in attested[g] else 0),
                             {k: f[k] for k in ("nom", "gen", "dat", "acc", "ins", "voc")}, n in attested[g]))
        import csv
        wd = defaultdict(int)
        for r in csv.DictReader(open(WEB / "uk" / "wd_uk_family_labels.csv", encoding="utf-8")):
            wd[r["l"]] += int(r["n"])
        for n, p in d["pairs"].items():
            rows.append(("last", "", n, wd.get(n, 0) + wd.get(p["f"]["nom"], 0),
                         {g: {k: p[g][k] for k in ("nom", "gen", "dat", "acc", "ins", "voc")} for g in "mf"},
                         n in wd or p["f"]["nom"] in wd))
    elif lang == "pl":
        m = {"nom": "nom", "gen": "gen", "dat": "dat", "acc": "acc", "ins": "inst", "voc": "voc"}
        for g, names in d["first"].items():
            for n, v in names.items():
                rows.append(("first", g, n, v["count"], {k: v["forms"][s][0] for k, s in m.items()}, True))
        for n, p in d["pairs"].items():
            rows.append(("last", "", n, p["count"], {g: {k: p[g][s][0] for k, s in m.items()} for g in "mf"}, True))
    else:
        for g, names in d["first"].items():
            for n, c in names.items():
                rows.append(("first", g, n, c, {k: n for k in ("nom", "gen", "dat", "acc", "ins", "voc")}, True))
        for n, c in d["last"].items():
            f = {k: n for k in ("nom", "gen", "dat", "acc", "ins", "voc")}
            rows.append(("last", "", n, c, {"m": f, "f": f}, True))
    return rows


def forms_of(row):
    f = row[4]
    return set(f["m"].values()) | set(f["f"].values()) if row[0] == "last" else set(f.values())


def main():
    vulgar = uk_vulgar()
    for lang in ("en", "es", "pl", "uk"):
        rows = load(lang)
        words = lower_words(lang)
        dropped = defaultdict(list)
        keep = []
        for r in rows:
            fs = forms_of(r)
            if any(len(x) < 3 or not LETTERS.match(x) for x in fs):
                dropped["shape"].append(r[2]); continue
            if any(x.lower() in words for x in fs):
                dropped["a word of the corpus"].append(r[2]); continue
            low = r[2].lower()
            if (lang == "uk" and any(x.lower() in vulgar for x in fs)) or \
               (lang == "pl" and any(low.startswith(s) for s in PL_VULGAR)):
                dropped["vulgar"].append(r[2]); continue
            keep.append(r)
        # a form of one that is another's nominative: both kept, the pair listed
        nominative = defaultdict(set)
        for r in keep:
            noms = {r[4]["m"]["nom"], r[4]["f"]["nom"]} if r[0] == "last" else {r[4]["nom"]}
            for x in noms:
                nominative[x].add(r[2])
        clashes = set()
        for r in keep:
            noms = {r[4]["m"]["nom"], r[4]["f"]["nom"]} if r[0] == "last" else {r[4]["nom"]}
            for x in forms_of(r) - noms:
                for other in nominative.get(x, ()):
                    if other != r[2]:
                        clashes.add(tuple(sorted((r[2], other))))
        firsts = {r[2] for r in keep if r[0] == "first"}
        both = sorted(r[2] for r in keep if r[0] == "last" and r[2] in firsts)   # Роман, Martin
        out = {"first": {"m": [], "f": []}, "last": [], "clashes": sorted(clashes), "both": both}
        for r in sorted(keep, key=lambda r: (-r[3], r[2])):
            item = {"name": r[2], "count": r[3], "attested": r[5], "forms": r[4]}
            (out["first"][r[1]] if r[0] == "first" else out["last"]).append(item)
        (WEB / "final").mkdir(exist_ok=True)
        (WEB / "final" / f"{lang}.json").write_text(json.dumps(out, ensure_ascii=False, indent=0), "utf-8")
        att = lambda xs: sum(1 for x in xs if x["attested"])
        print(f"== {lang}: men's names {len(out['first']['m'])} (attested {att(out['first']['m'])}), "
              f"women's {len(out['first']['f'])} (attested {att(out['first']['f'])}), "
              f"surnames {len(out['last'])} (attested {att(out['last'])}), clashing pairs {len(clashes)}")
        for why, xs in dropped.items():
            print(f"   dropped, {why}: {len(xs)}, e.g. {xs[:12]}")
        rnd = random.Random(0)
        for g in "mf":
            print(f"   {g} top:", [x["name"] for x in out["first"][g][:15]])
            print(f"   {g} random:", [x["name"] for x in rnd.sample(out["first"][g], min(15, len(out["first"][g])))])
        print("   surnames top:", [x["name"] for x in out["last"][:15]])
        print("   surnames random:", [x["name"] for x in rnd.sample(out["last"], 15)])


main()
