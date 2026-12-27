"""Write the checked lists (names_final.py) as the languages' data:
nsm/langs/<lang>/first_names.yaml and surnames.yaml.

    python -I tools/names/export.py <final dir> <repo dir>

Left out on the way:
- a hyphenated name: the held-out check reads a text word by word;
- uk: a first name no Ukrainian list attests, unless Wikidata has a
  given name of its gender by that Ukrainian label (`uk_given_<m|f|u>.csv`
  in the final dir, from query.wikidata.org: the labels of the items of
  male, female and unisex given name): so not a god, a character or a
  diminutive (Нептун, Тарзан, Сірьожа), and never one that ends like a
  diminutive (Юлька, Петрик). A name kept so is `rare` (Джошуа,
  Аманда): the grammar says how often it is drawn. And a surname no
  source attests that ends in none of the usual Ukrainian endings
  (Мальборо, Делоне);
- a first name the census wrote short or misspelt: one letter short of
  a name of its gender at least SLIP times as frequent, or that name
  with two letters swapped (Barbar, Marth; Joesph, Particia), and the
  census's abbreviations (Chas, Robt, Eliz);
- a name or surname one of whose forms is a word of the language's
  own files in any case (`vocabulary`): a word the corpus says only at
  the start of a sentence (pl «Tutaj», en "Bye"), or a title (pl «Pan»,
  es «Doña»). names_final.py has left out the words it writes in lower
  case already;
- surnames past the MOST_SURNAMES most frequent.
"""
import csv
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
FINAL, REPO = Path(sys.argv[1]), Path(sys.argv[2])
MOST_SURNAMES = 12_000
SLIP = 20
ABBREVIATIONS = {"Chas", "Robt", "Eliz", "Wm", "Thos", "Jas", "Geo", "Saml", "Benj", "Jno", "Edw"}
CASES = {"gen": "gen", "dat": "dat", "acc": "obj", "ins": "ins", "voc": "voc"}
DIMINUTIVE = {"m": ("ько", "сик", "чик", "усь", "юсь", "ньо", "ик"),
              "f": ("ька", "чка", "шка", "уся", "юся", "йка", "нька", "уня", "юня")}
UK_SURNAME = ("енко", "ко", "ук", "юк", "ський", "цький", "зький", "ич", "ак", "як", "ець",
              "ій", "ий", "ан", "ин", "ів", "їв", "ар", "ач", "ун", "ал", "ло", "ей", "ик",
              "ень", "ай")
HEAD = {
    "first_names": """# First names — {language}. A record's people are given names
# from here (core/names.py), each of its gender; a form not listed is the
# name itself. A `rare` name is drawn as often as the grammar's
# `naming: rare` says. Sources: tools/names/SOURCES.md.
""",
    "surnames": """# Surnames — {language}. A man's and, after it, a woman's of the same
# family where they differ (`of`); a form not listed is the surname
# itself. Sources: tools/names/SOURCES.md.
""",
}
LANGUAGE = {"en": "English", "es": "español", "pl": "polski", "uk": "українська",
            "de": "Deutsch", "fr": "français"}


def scalar(text: str) -> str:
    return f'"{text}"' if any(c in text for c in ",:{}[]#'\"") else text


def line(record: dict) -> str:
    return "- {" + ", ".join(f"{k}: {scalar(v)}" for k, v in record.items()) + "}"


def forms(found: dict) -> dict:
    """The cases that differ from the nominative, by the corpus's keys."""
    return {ours: found[theirs] for theirs, ours in CASES.items()
            if found.get(theirs, found["nom"]) != found["nom"]}


def given(gender: str) -> set[str]:
    """The Ukrainian labels of Wikidata's given names of the gender."""
    return {row["l"].strip() for kind in (gender, "u")
            for row in csv.DictReader(open(FINAL / f"uk_given_{kind}.csv", encoding="utf-8"))}


def slips(names: list[dict]) -> set[str]:
    """The names that are a far more frequent one cut short by a letter
    or with two letters swapped: a clerk's slip, not a name."""
    count = {x["name"]: x["count"] for x in names}
    least = min((n for n in count.values() if n > 0), default=1)   # a name no one counted
    out = set()
    for name, n in count.items():
        near = {other for other in count if other[:-1] == name}
        near |= {name[:i] + name[i + 1] + name[i] + name[i + 2:] for i in range(len(name) - 1)}
        if any(other != name and count.get(other, 0) >= SLIP * max(n, least) for other in near):
            out.add(name)
    return out | ABBREVIATIONS


WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
COMMENT = re.compile(r"(?:^|\s)#.*$")
NAMES = re.compile(r"^-?\s*(?:name|gen|dat|obj|ins|voc|genp|objp|acc|loc|nom): (.+)$")


def vocabulary(lang: str) -> set[str]:
    """Every word of the language's files, lower case, comments left out,
    but for the people's names of names.yaml: what a name must not be."""
    folder = REPO / "nsm" / "langs" / lang
    words, names = set(), set()
    for path in folder.glob("*.yaml"):
        if path.stem in ("first_names", "surnames"):
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = COMMENT.sub("", line)
            words |= {w.lower() for w in WORD.findall(line)}
            if path.stem == "names" and (m := NAMES.match(line.strip())):
                names |= {w.lower() for w in WORD.findall(m.group(1))}
    return words - names


_VOCABULARY: dict[str, set[str]] = {}


def said(forms, lang: str) -> bool:
    """Whether a form is a word of the language's files (`vocabulary`)."""
    if lang not in _VOCABULARY:
        _VOCABULARY[lang] = vocabulary(lang)
    return any(form.lower() in _VOCABULARY[lang] for form in forms)


def first_names(lang: str, data: dict) -> list[str]:
    out = []
    for gender in "mf":
        known = given(gender) if lang == "uk" else set()
        slipped = slips(data["first"][gender])
        for x in sorted(data["first"][gender], key=lambda x: x["name"]):
            name = x["name"]
            if "-" in name or name in slipped or said(x["forms"].values(), lang):
                continue
            if lang == "uk" and not x["attested"] and (
                    name not in known or name.endswith(DIMINUTIVE[gender])):
                continue
            rare = {"rare": "true"} if lang == "uk" and not x["attested"] else {}
            out.append(line({"name": name, "gender": gender, **rare, **forms(x["forms"])}))
    return out


def surnames(lang: str, data: dict) -> list[str]:
    chosen = [x for x in data["last"] if "-" not in x["name"]
              and (lang != "uk" or x["attested"] or x["name"].endswith(UK_SURNAME))
              and not said([*x["forms"]["m"].values(), *x["forms"]["f"].values()], lang)]
    chosen = sorted(sorted(chosen, key=lambda x: -x["count"])[:MOST_SURNAMES], key=lambda x: x["name"])
    out = []
    for x in chosen:
        m, f = x["forms"]["m"], x["forms"]["f"]
        if m == f and not forms(m):                 # Smith, García: one for both
            out.append(line({"surname": m["nom"]}))
            continue
        out.append(line({"surname": m["nom"], "gender": "m", **forms(m)}))
        out.append(line({"surname": f["nom"], "gender": "f", "of": m["nom"], **forms(f)}))
    return out


for lang in ("en", "es", "pl", "uk"):
    data = json.load(open(FINAL / f"{lang}.json", encoding="utf-8"))
    for kind, lines in (("first_names", first_names(lang, data)), ("surnames", surnames(lang, data))):
        path = REPO / "nsm" / "langs" / lang / f"{kind}.yaml"
        path.write_text(HEAD[kind].format(language=LANGUAGE[lang]) + "\n".join(lines) + "\n",
                        encoding="utf-8")
        print(lang, kind, len(lines), f"{path.stat().st_size / 1e6:.1f} MB")
