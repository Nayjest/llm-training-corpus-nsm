"""Write each language's words of the book senses with their forms.

    python -m nsm.lexicon.forms             # every language
    python -m nsm.lexicon.forms --lang uk

A one-off step, like `build.py`. For every sense of the network
(`senses.yaml`), and every card or prime a sense or a template names, a
language's word and its forms come from

- `sources/senses/<code>.yaml`: the sense's lemma, a verb's object frame
  (`obj`: «комусь», "someone"; `senses.py` says what it is), and the forms the
  dictionaries do not give: a Polish noun's twelve, a German noun's eight,
  a Spanish or French noun's two, an adjective's four in Spanish and
  French, a verb's present; and the lines of a sense said in NSM lines;
- VESUM (`dictionary.py`) for every Ukrainian form;
- rules for what is regular: English, a Polish adjective's cases from its
  masculine, a German adjective's endings.

A card's word is its `word` in `definitions.yaml`; a source record may
give its forms. What this writes, `nsm/langs/<code>/senses.yaml`, is what
generation reads: no dictionary is needed after it. A word with no forms
is reported and left out, and so is every sense that names it in that
language (`nsm.audit` counts them).
"""

from __future__ import annotations

import argparse
import bz2
import re
import sys
from collections import defaultdict

from nsm.core import yamlio
from nsm.lexicon import dictionary
from nsm.lexicon.senses import LANGS, ROOT, every_template, literal, network, templates

SOURCES = ROOT / "sources" / "senses"
CASES = {"v_naz": "nom", "v_rod": "gen", "v_dav": "dat", "v_zna": "acc", "v_oru": "ins",
         "v_mis": "loc", "v_kly": "voc"}
SKIP = (":arch", ":rare", ":bad", ":alt", ":short", ":long", ":subst", ":slang", ":abbr")
# the order of a noun's forms in a source record, by language
NOUN_CASES = {"pl": ("nom", "gen", "dat", "acc", "ins", "loc"),
              "de": ("nom", "acc", "dat", "gen"),
              "es": ("",), "fr": ("",)}
PRIMES = {"big", "small", "good", "bad", "true", "people", "someone", "something"}


def source(code: str) -> dict[str, dict]:
    """The language's source records: `<code>.yaml`, or every part in
    `<code>/`, in the order of their names; a later record of an id
    replaces an earlier one."""
    paths = sorted((SOURCES / code).glob("*.yaml")) or [SOURCES / f"{code}.yaml"]
    found: dict[str, dict] = {}
    for path in paths:
        if path.exists():
            for r in yamlio.loads(path.read_text(encoding="utf-8")):
                found[r["id"]] = {**found.get(r["id"], {}), **r}
    return {i: r for i, r in found.items() if not r.get("drop")}


def card_words(code: str) -> dict[str, str]:
    """The word of every hand-written card, as the language quotes it."""
    path = LANGS / code / "definitions.yaml"
    return {r["id"]: r["word"] for r in yamlio.loads(path.read_text(encoding="utf-8")) if "id" in r}


def needed(code: str) -> dict[str, list[str]]:
    """Every id the language needs a word for, and the parts of speech
    the senses name it in, its own first."""
    found: dict[str, list[str]] = defaultdict(list)
    for t in every_template(templates(code)):
        for card in literal(code, t):
            found[card].append("verb")
    for s in network().values():
        found[s.id].insert(0, s.pos)
        if s.nsm:
            continue
        for name in s.names:
            found[name].append(s.role_pos(name))
    return {i: list(dict.fromkeys(p)) for i, p in found.items()}


# --------------------------------------------------------------- Ukrainian

def uk_key(pos: str, tag: str) -> str | None:
    parts = tag.split(":")
    case = next((CASES[p] for p in parts if p in CASES), None)
    if pos in ("noun", "numr"):
        number = "pl" if "p" in parts else "sg"
        return f"{number}.{case}" if case else None
    if pos == "adj":
        gender = next((p for p in parts if p in ("m", "f", "n", "p")), None)
        if not (gender and case):
            return None
        g = "pl" if gender == "p" else gender
        return f"{g}.{case}.anim" if "ranim" in parts else f"{g}.{case}"
    if pos == "verb":
        if "inf" in parts:
            return "inf"
        if "past" in parts:
            g = next((p for p in parts if p in ("m", "f", "n", "p")), "")
            return f"past.{'pl' if g == 'p' else g}"
        for tense, name in (("pres", "pres"), ("futr", "fut"), ("impr", "imp")):
            if tense in parts:
                n = "pl" if "p" in parts else "sg"
                person = next((p for p in parts if p in ("1", "2", "3")), "")
                return f"{name}.{person}{n}"
        return None
    if pos == "adv":
        return "base"
    return None


def preferred(key: str, variants: list[str], paradigm: dict[str, list[str]], animate: bool) -> str:
    """The form a key is said by: VESUM's first, but «-ому» for «-ім»
    («великому», not «великім»), a thing's locative in «-у» or «-і», not
    the dative's «-ові» («на шляху», «у сараї», «на ринку», not «на
    шляхові», «у сараєві», «на ринкові»), a reflexive verb's «-ся», not
    «-сь» («здавався»), and an animate noun's accusative plural like its
    genitive («бачу китів»)."""
    if key.endswith(".loc"):
        for v in variants:
            if v.endswith("ому"):
                return v
        if not animate and key == "sg.loc":       # «сараєві», but «дереві», «острові» are right
            dative = set(paradigm.get("sg.dat", []))
            plain = [v for v in variants if not (v.endswith(("ові", "еві", "єві")) and v in dative)]
            if plain:
                return plain[0]
    if animate and key == "pl.acc":
        gen = paradigm.get("pl.gen", [])
        for v in variants:
            if v in gen:
                return v
    if variants[0].endswith("сь"):
        for v in variants:
            if v.endswith("ся"):
                return v
    return variants[0]


def ukrainian(wanted: dict[tuple[str, str], bool]) -> dict[tuple[str, str], dict]:
    """VESUM's paradigms: (lemma, part of speech) → {gender, forms}; an
    animate noun's paradigm where the lemma has two and the sense is
    animate (`wanted`: (lemma, part of speech) → animate)."""
    found: dict[tuple[str, str], list[dict]] = defaultdict(list)
    current: dict | None = None
    with bz2.open(dictionary.VESUM, "rt", encoding="utf-8") as handle:
        for raw in handle:
            body = raw.split("#")[0].rstrip()
            parts = body.split()
            if len(parts) < 2:
                continue
            form, tag = parts[0], parts[1]
            if body[0] not in " \t":
                pos = tag.split(":")[0]
                current = None
                if pos == "numr" and (form, "noun") in wanted:     # «сорок»: a number, said as a noun
                    pos = "noun"
                if (form, pos) in wanted and ":prop" not in tag:
                    current = {"pos": tag.split(":")[0], "tag": tag, "variants": {}}
                    found[form, pos].append(current)
            if current is None or any(s in tag for s in SKIP):
                continue
            key = uk_key(current["pos"], tag)
            if key:
                current["variants"].setdefault(key, []).append(form)
    result = {}
    for (lemma, pos), paradigms in found.items():
        animate = wanted[lemma, pos]
        paradigms.sort(key=lambda p: (("anim" in p["tag"].split(":")) != animate))
        p = paradigms[0]
        parts = p["tag"].split(":")
        forms = {key: preferred(key, v, p["variants"], "anim" in parts)
                 for key, v in p["variants"].items()}
        for key in [k for k in forms if k.startswith("fut.")]:   # «винайде»: a perfective's present
            forms.setdefault("pres." + key[4:], forms[key])
        gender = next((g for g in ("m", "f", "n") if g in parts), "")
        if pos == "noun" and ("ns" in parts or not gender):
            gender = "pl"
        result[lemma, pos] = {"gender": gender, "forms": forms,
                              "animate": pos == "noun" and "anim" in parts}
    return result


# ------------------------------------------------------------------ rules

IRREGULAR_PLURAL = {"leaf": "leaves", "wolf": "wolves", "knife": "knives", "life": "lives",
                    "man": "men", "woman": "women", "child": "children", "foot": "feet",
                    "tooth": "teeth", "mouse": "mice", "person": "people", "fish": "fish",
                    "sheep": "sheep", "deer": "deer", "half": "halves", "shelf": "shelves",
                    "wife": "wives", "thief": "thieves", "goose": "geese", "ox": "oxen",
                    "calf": "calves", "loaf": "loaves", "self": "selves", "wheat": "wheat"}
IRREGULAR_THIRD = {"have": "has", "be": "is", "do": "does", "go": "goes"}


def english(lemma: str, pos: str, record: dict) -> dict[str, str]:
    if pos == "noun":
        if "plural" in record:
            pl = record["plural"]
        elif lemma in IRREGULAR_PLURAL:
            pl = IRREGULAR_PLURAL[lemma]
        elif lemma.endswith("man") and lemma not in ("human", "german", "roman"):
            pl = lemma[:-3] + "men"                 # "gentlemen", "workmen"
        elif lemma.endswith("is") and len(lemma) > 4:
            pl = lemma[:-2] + "es"                  # "axes", "bases", "analyses"
        elif lemma.endswith("y") and lemma[-2:-1] not in "aeiou":
            pl = lemma[:-1] + "ies"
        elif lemma.endswith(("s", "sh", "ch", "x", "z")):
            pl = lemma + "es"
        else:
            pl = lemma + "s"
        return {"sg": lemma, "pl": pl}
    if pos == "verb":
        head, _, rest = lemma.partition(" ")
        if head in IRREGULAR_THIRD:
            third = IRREGULAR_THIRD[head]
        elif head.endswith("y") and head[-2:-1] not in "aeiou":
            third = head[:-1] + "ies"
        elif head.endswith(("s", "sh", "ch", "x", "z", "o")):
            third = head + "es"
        else:
            third = head + "s"
        third = " ".join([third, rest]).strip()
        return {"inf": lemma, "3sg": record.get("3sg", third), "3pl": lemma}
    return {"base": lemma}


def polish_adjective(lemma: str) -> dict[str, str]:
    """A Polish adjective's forms from its masculine: «duży», «wysoki», «tani»."""
    if lemma.endswith("y"):
        s, soft = lemma[:-1], False
    elif lemma.endswith(("ki", "gi")):
        s, soft = lemma[:-1], True
    elif lemma.endswith("i"):
        s, soft = lemma[:-1] + "i", False
    else:
        return {"base": lemma}
    y = "i" if soft else "" if lemma.endswith("i") else "y"     # «wysokim», «tanim», «dużym»
    e = "ie" if soft else "e"
    return {"m.nom": lemma, "f.nom": s + "a", "n.nom": s + e, "pl.nom": s + e,
            "m.gen": s + e + "go", "f.gen": s + ("iej" if soft else "ej"), "n.gen": s + e + "go",
            "m.dat": s + e + "mu", "f.dat": s + ("iej" if soft else "ej"), "n.dat": s + e + "mu",
            "m.acc": lemma, "f.acc": s + "ą", "n.acc": s + e,
            "m.ins": s + y + "m", "f.ins": s + "ą", "n.ins": s + y + "m",
            "m.loc": s + y + "m", "f.loc": s + ("iej" if soft else "ej"), "n.loc": s + y + "m",
            "pl.gen": s + y + "ch", "pl.dat": s + y + "m", "pl.acc": s + e, "pl.ins": s + y + "mi",
            "pl.loc": s + y + "ch", "base": lemma}


DE_ENDINGS = {
    "none": {"m": ("er", "en", "em", "en"), "f": ("e", "e", "er", "er"),
             "n": ("es", "es", "em", "en"), "pl": ("e", "e", "en", "er")},
    "der": {"m": ("e", "en", "en", "en"), "f": ("e", "e", "en", "en"),
            "n": ("e", "e", "en", "en"), "pl": ("en", "en", "en", "en")},
    "ein": {"m": ("er", "en", "en", "en"), "f": ("e", "e", "en", "en"),
            "n": ("es", "es", "en", "en"), "pl": ("en", "en", "en", "en")},
}


def german_adjective(base: str, stem: str = "", fixed: bool = False) -> dict[str, str]:
    """A German adjective's endings after no article, «der» and «ein»: on
    the stem a source gives («nächst» of «nächster»), «bös» of «böse»;
    none on a word that takes none («genug»)."""
    if not stem:
        stem = base
        if base == "hoch":
            stem = "hoh"
        elif base.endswith("el"):
            stem = base[:-2] + "l"
        elif base.endswith(("auer", "euer")):
            stem = base[:-2] + "r"
        elif base.endswith("e"):
            stem = base[:-1]
    forms = {"base": base}
    for decl, table in DE_ENDINGS.items():
        for klass, ends in table.items():
            for case, end in zip(("nom", "acc", "dat", "gen"), ends):
                forms[f"{klass}.{decl}.{case}"] = base if fixed else stem + end
    return forms


def split(value: str) -> list[str]:
    return [v.strip() for v in str(value).split(",")]


def from_source(code: str, pos: str, r: dict) -> dict | None:
    """A word's gender and forms from its source record."""
    lemma = r["lemma"]
    if pos == "noun":
        if "n" not in r:
            return None
        sg, _, pl = str(r["n"]).partition("|")
        cases = NOUN_CASES[code]
        forms = {}
        for number, part in (("sg", sg), ("pl", pl)):
            values = split(part) if part.strip() else []
            if values and len(values) != len(cases):
                raise SystemExit(f"{code}: {r['id']}: {len(values)} {number} forms, "
                                 f"{len(cases)} wanted: {r['n']}")
            for case, v in zip(cases, values):
                forms[f"{number}.{case}" if case else number] = v
        return {"gender": r.get("gender", ""), "forms": forms}
    if pos == "adj":
        if code == "pl":
            return {"forms": polish_adjective(lemma)}
        if code == "de":
            return {"forms": german_adjective(lemma, r.get("stem", ""), bool(r.get("indeclinable")))}
        values = split(r.get("a", ""))
        if len(values) != 4:
            return None
        return {"forms": dict(zip(("m.sg", "f.sg", "m.pl", "f.pl"), values)) | {"base": values[0]},
                "before": bool(r.get("before"))}
    if pos == "verb":
        values = split(r.get("v", ""))
        if len(values) < 3:
            return None
        keys = ("inf", "3sg", "3pl", "3sg.sub") if code == "de" else ("inf", "3sg", "3pl")
        forms = dict(zip(keys, values))
        forms.setdefault("3sg.sub", forms["3sg"])
        return {"forms": forms}
    return {"forms": {"base": lemma}}


ARTICLES = {"es": {"m": "los", "f": "las"}, "fr": {"m": "les", "f": "les"}}
DEFINITE = {"es": {"m": "el", "f": "la"}, "fr": {"m": "le", "f": "la"}}
INDEFINITE = {"es": {"m": "un", "f": "una"}, "fr": {"m": "un", "f": "une"},
              "de": {"m": "ein", "f": "eine", "n": "ein"}}


def what_about(code: str, lemma: str, found: dict) -> dict:
    """How the meaning records ask of a noun: «Що таке {what}?», «Розкажи
    про {about}», as the language's hand-written cards give them."""
    forms, gender = found["forms"], found.get("gender", "")
    if code == "en":       # "What is heat?", not "What is a heat?"
        if found.get("mass"):
            return {"what": lemma, "about": lemma}
        return {"what": article(lemma), "about": forms["pl"]}
    if code == "uk":
        return {"what": lemma, "about": forms.get("pl.acc", lemma)}
    if code == "pl":
        return {"what": lemma, "about": forms.get("pl.loc") or forms.get("sg.loc", lemma)}
    mass = found.get("mass")
    if code == "de":       # «Was ist Eisen?»
        if mass:
            return {"what": lemma, "about": lemma}
        return {"what": f"{INDEFINITE['de'].get(gender, 'ein')} {lemma}",
                "about": forms.get("pl.nom", lemma)}
    # «¿Qué es el hierro?», «un alma»; «Qu'est-ce que l'acier ?»
    stressed = code == "es" and gender == "f" and stressed_a(lemma)
    if mass:
        if code == "fr":
            the = "l'" if lemma[:1].lower() in "aeiouhéèêàâîôûœ" else DEFINITE["fr"].get(gender, "le") + " "
        else:
            the = ("el" if stressed else DEFINITE[code].get(gender, "el")) + " "
        return {"what": the + lemma, "about": the + lemma}
    a = "un" if stressed else INDEFINITE[code].get(gender, "un")
    return {"what": f"{a} {lemma}",
            "about": f"{ARTICLES[code].get(gender, 'los')} {forms.get('pl', lemma)}"}


MASS = 0.05     # an English noun whose plural the books write this rarely is a mass noun


def english_mass() -> frozenset[str]:
    """The senses English says with no plural: a sense is mass in every language."""
    path = LANGS / "en" / "senses.yaml"
    if not path.exists():
        return frozenset()
    return frozenset(r["id"] for r in yamlio.loads(path.read_text(encoding="utf-8")) if r.get("mass"))


def mass(code: str, lemma: str, forms: dict[str, str], id_: str = "") -> bool:
    """A noun said with no plural: in English one the training books write
    in the plural seldom («copper», «information»); in another language the
    same sense, or one with no plural forms."""
    if code != "en":
        return id_ in english_mass() or not any(k == "pl" or k.startswith("pl.") for k in forms)
    from nsm.lexicon import books
    counts = books.tokens("en")
    plural = forms.get("pl", "")
    return plural != lemma and counts.get(plural, 0) < MASS * counts.get(lemma, 0)


# "a unit", "a European", "a one-way", "an hour": a vowel letter, a consonant sound
CONSONANT_SOUND = ("uni", "use", "usa", "usu", "uti", "ura", "uro", "eu", "one")
VOWEL_SOUND = ("hour", "honest", "honor", "honour", "heir")


def article(word: str) -> str:
    low = word.lower()
    vowel = (low[:1] in "aeiou" and not low.startswith(CONSONANT_SOUND)) or low.startswith(VOWEL_SOUND)
    return ("an " if vowel else "a ") + word


def stressed_a(word: str) -> bool:
    """A Spanish word whose first syllable is a stressed «a»: «agua»,
    «hacha», «águila», «área», not «abeja»: «el agua» but «la abeja»."""
    low = word.lower()
    rest = low[1:] if low.startswith("h") else low
    if rest[:1] == "á":
        return True
    if rest[:1] != "a" or any(ch in "éíóú" for ch in rest):
        return False
    syllables = len(re.findall(r"[aeiouáéíóúü]+", rest))
    return syllables == 2 and rest[-1:] in "aeiouns"


def hand_areas() -> dict[str, str]:
    """The area of every hand-written card, read from its file."""
    found = {}
    for path in sorted((ROOT.parent / "concepts").glob("*.yaml")):
        if path.stem not in ("areas", "english", "world"):
            for r in yamlio.loads(path.read_text(encoding="utf-8")):
                if "id" in r:
                    found[r["id"]] = path.stem
    return found


# ---------------------------------------------------------------- writing

def build(code: str, folder=None) -> list[str]:
    """Write the language's `senses.yaml` (into `folder`, for a check);
    return what it could not find."""
    senses = network()
    own = source(code)
    cards = card_words(code)
    missing: list[str] = []
    wanted: dict[str, tuple[str, list[str]]] = {}      # id → (lemma, parts of speech)
    for id_, pos in needed(code).items():
        r = own.get(id_, {})
        lemma = r.get("lemma") or (id_ if code == "en" and id_ in senses else cards.get(id_))
        if not lemma and code == "en" and id_ in PRIMES:
            lemma = "person" if id_ == "people" else id_
        if not lemma:
            missing.append(f"{code}: no word for {id_} ({pos})")
            continue
        if code == "en":
            lemma = lemma.removeprefix("to ").removeprefix("a ").removeprefix("an ")
        wanted[id_] = (lemma, pos)
    table = {}
    if code == "uk":
        animate = {i for i, s in senses.items() if s.genus in ("animal", "someone", "fish", "bird")}
        # a verb of a few words takes its first word's forms: «віддає перевагу»
        table = ukrainian({(lemma.split()[0] if p == "verb" else lemma, p): i in animate
                           for i, (lemma, pos) in wanted.items()
                           for p in pos if " " not in lemma or p == "verb"})
    records = []
    areas = hand_areas()
    asked = {r.get(k, "").lower() for r in yamlio.loads((LANGS / code / "definitions.yaml").read_text(
        encoding="utf-8")) if "id" in r for k in ("what", "who") if r.get(k)}
    for id_, (lemma, parts) in wanted.items():
        r = own.get(id_) or {"id": id_, "lemma": lemma}
        sense = senses.get(id_)
        pos = parts[0]
        record: dict = {"id": id_, "word": r.get("word") or cards.get(id_) or lemma}
        if id_ in PRIMES and id_ not in cards:
            record["prime"] = True
        found = None
        for p in parts:                # every part of speech it is named in
            if code == "en":
                one = {"forms": english(lemma, p, r)}
            elif code == "uk":
                one = table.get((lemma, p))
                head, _, rest = lemma.partition(" ")
                if one is None and p == "verb" and rest and (head, p) in table:
                    one = {**table[head, p], "forms": {k: f"{v} {rest}"
                                                       for k, v in table[head, p]["forms"].items()}}
                if one is None and p == "adv":
                    one = {"forms": {"base": lemma}}
            else:
                one = from_source(code, p, {**r, "lemma": r.get("lemma", lemma)})
            if one is None:
                if p == pos:
                    break
                continue
            if found is None:
                found = one
            else:
                found = {**one, **found, "forms": {**one["forms"], **found["forms"]}}
        if found is None and sense is None and " " in lemma:
            found = {"forms": {}}
        if found is None:
            missing.append(f"{code}: {id_} «{lemma}» ({pos}) has no forms")
            continue
        if found.get("gender"):
            record["gender"] = found["gender"]
        if found.get("before"):
            record["before"] = True
        if found.get("animate") or found.get("gender") in ("m1", "m2"):
            record["animate"] = True
        if "obj" in r and "verb" in parts:      # the verb's object frame: «комусь»
            record["obj"] = str(r["obj"] or "")
        if found["forms"]:       # an empty map would swallow the records after it
            record["forms"] = found["forms"]
            if r.get("in") and code != "en":     # where things of a kind are: «на фермах»
                record["forms"]["in"] = r["in"]
            if r.get("at"):                      # where one of it is: «на кухні», «по мосту»
                record["forms"]["at"] = r["at"]
        # `mass: false` in a source keeps a noun the books seldom write in
        # the plural countable: "a course", "an origin"
        if pos == "noun" and r.get("mass", mass(code, lemma, found["forms"], id_)):
            record["mass"] = True
        if code == "en" and "noun" in parts and found["forms"]:
            # a noun with its article, and as said of things of its kind or
            # as what things are made of: "a whale", "wood"; "whales", "wood"
            sg = found["forms"]["sg"]
            plain = record.get("mass") or id_ in PRIMES
            matter = (senses[id_].area if sense else areas.get(id_)) == "matter"
            record["forms"]["a.sg"] = sg if plain or sg.startswith("the ") else article(sg)
            record["forms"]["bare"] = sg if plain or matter else found["forms"]["pl"]
            # where things of a kind are: "in rivers", "in water", or as a
            # source says it: "in the sea", "on farms"
            record["forms"]["in"] = r.get("in") or f"in {record['forms']['bare']}"
        if code == "es" and "noun" in parts and found.get("gender") == "f" and stressed_a(lemma):
            record["forms"].update({"el.f.sg": "el", "un.f.sg": "un"})
        if code == "en" and "adj" in parts and found["forms"]:
            record["forms"]["a.base"] = article(found["forms"]["base"])
        if sense and sense.nsm and code != "en":
            if not r.get("lines"):
                missing.append(f"{code}: {id_} says NSM lines, and has none")
                continue
            record["lines"] = list(r["lines"])
        if sense and pos == "noun":
            record.update(what_about(code, lemma, {**found, "mass": record.get("mass")}))
            if record.get("what", "").lower() in asked:      # «un papel» is the card role's
                del record["what"]
        if sense and pos == "verb" and code == "en":
            record["word"] = f"to {lemma}"
        records.append(record)
    # a word is one card's: a card's own, then the more frequent sense's
    # (the network's order); the later sense is not said in this language
    taken = {w.lower() for i, w in cards.items()}
    rank = {i: n for n, i in enumerate(senses)}
    dropped = set()
    for record in sorted(records, key=lambda r: rank.get(r["id"], -1)):
        word = record["word"].lower()
        if record["id"] in senses and record["id"] not in cards:
            if word in taken:
                missing.append(f"{code}: {record['id']} «{record['word']}» is another card's word")
                dropped.add(record["id"])
                continue
            taken.add(word)
    records = [r for r in records if r["id"] not in dropped]
    path = folder / f"{code}.yaml" if folder else LANGS / code / "senses.yaml"
    head = (f"# The words of the book senses (nsm/lexicon/senses.yaml) and of what they name,\n"
            f"# with their forms. Written by `python -m nsm.lexicon.forms --lang {code}`; do not\n"
            f"# edit by hand: change nsm/lexicon/sources/senses/{code}.yaml.\n\n")
    path.write_text(head + yamlio.dumps(records), encoding="utf-8")
    return missing


def check(code: str, part: str) -> None:
    """Build the language from its sources into a folder of its own, and
    print what keeps the senses of one source part from being said."""
    import os
    import tempfile
    from pathlib import Path
    from nsm.lexicon import senses
    ids = {r["id"] for r in yamlio.loads(Path(part).read_text(encoding="utf-8"))}
    with tempfile.TemporaryDirectory() as folder:
        missing = build(code, Path(folder))
        os.environ["NSM_SENSES_DIR"] = folder
        senses.words.cache_clear()
        senses.definitions.cache_clear()
        from nsm.core import meaning
        meaning.source.cache_clear()
        found = [m for m in missing if any(f" {i} " in f"{m} " or f" {i} «" in m for i in ids)]
        found += senses.problems(code, frozenset(ids))
    print("\n".join(found) or "no problems")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lang", action="append")
    parser.add_argument("--check", metavar="PART",
                        help="check one source part, writing nothing: python -m "
                             "nsm.lexicon.forms --lang pl --check nsm/lexicon/sources/senses/pl/1.yaml")
    args = parser.parse_args()
    if args.check:
        check(args.lang[0], args.check)
        return
    for code in args.lang or ("en", "uk", "pl", "es", "fr", "de"):
        missing = build(code)
        print(f"{code}: {len(missing)} missing")
        for line in missing[:40]:
            print("  " + line)


if __name__ == "__main__":
    main()
