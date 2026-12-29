"""The book senses: the books' words, each defined through words defined before it.

The network (`senses.yaml`) says what each sense is, the same in every
language: its genus, a trait, a relation or two to other senses and
cards, or a few lines of NSM English. A language says it with its own
words and their forms (`nsm/langs/<code>/senses.yaml`, which `python -m
nsm.lexicon.forms` writes) and the line templates of its grammar
(`senses:` in `grammar.yaml`). From them come

- `cards()`: one concept card a sense, its explication the English lines;
- `definitions(code)`: each card's lines in the language, braces kept, as
  `definitions.yaml` gives them for a card written by hand.

So a sense is a card like any other: `nsm.concepts` gives it its level
from what it names, the meaning records define it, `nsm.audit` holds its
lines to the language's NSM, and the records that say it come after its
definition.

A template slot names a role and a form. The roles are `G` the genus, `A`
the trait, `X` the sense a relation names, a card by its id
(`{make:pres.3pl}`), or a table of the section (`{it:@G.sg.loc}`, an
article `{el:@X.sg}`). The form is a key of the word's forms; `@R.<n>`
first takes the agreement class of the role's word in the number `n`
(the section's `classes`: «f» for «тварина» in the singular, «f.sg» in
Spanish), then the rest of the key: `{A:@G.sg.nom}` is «велика» with
«тварина». A sense that is a prime («великий», "people") is said in no
braces, as the language's NSM says it.

A verb says its object frame where it cannot go without an object or
takes another than «something»: its word's `obj` («комусь» of «допомагати»,
"someone" of "help"), which `{X:obj}` says in no braces, or nothing where
the verb says none. A template that names a default object says it in its
`any` variant beside an `obj` one, picked when the verb says its own, as
`in_form` is when a noun says where. Next to its verb, the object goes
after a word the grammar's `clitics` names («sich an etwas erinnert»,
«się czymś cieszy») and before the tail after «~» of a German verb
(«stellt etwas her»).
"""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from nsm.core import yamlio

ROOT = Path(__file__).resolve().parent
NETWORK = ROOT / "senses.yaml"
LANGS = ROOT.parent / "langs"
POS = ("noun", "verb", "adj", "adv")
# genera that are primes: the template says them, they name no card
HEADS = {"noun": ("someone", "something", "place", "part", "time"),
         "verb": ("do", "move", "say", "see", "hear", "feel", "think", "know", "want",
                  "happen", "live", "die", "touch")}
# what a record of each part of speech may say, in this order; a noun's
# `event`, `act` and `quality` stand for a genus, as a verb's `make`,
# `become` and `same` and the adjectives' and adverbs' shapes do
SHAPES = {"noun": ("event", "act", "quality"),
          "verb": ("make", "become", "same"),
          "adj": ("very", "not", "same"),
          "adv": ("like", "same")}
RELATIONS = {"noun": ("lives", "in", "of", "from", "for", "does", "where", "has", "like"),
             "verb": ("how", "what"),
             "adj": (), "adv": ()}
# the part of speech of what a role names
ROLE_POS = {"is": None, "trait": "adj", "lives": "noun", "in": "noun", "of": "noun",
            "from": "noun", "for": "verb", "does": "verb", "where": "verb", "has": "noun",
            "like": None, "how": "adv", "what": "noun", "event": "verb", "act": "verb",
            "quality": "adj", "make": "adj", "become": "adj", "same": None, "very": "adj",
            "not": "adj"}
SLOT = re.compile(r"\{(\w+)(?::([^{}]*))?\}")
ROLES = ("G", "A", "X", "W", "O")


@dataclass(frozen=True, slots=True)
class Sense:
    id: str
    pos: str
    area: str = ""
    genus: str = ""
    trait: str = ""
    relations: tuple[tuple[str, str], ...] = ()   # (key, sense) in the order of RELATIONS
    shape: tuple[str, str] = ("", "")             # a shape of SHAPES and what it names
    nsm: tuple[str, ...] = ()                     # NSM English lines, braces kept
    by: str = ""                                  # a verb: `something` where things do it
    who: str = ""                                 # `quality`, `make`: `someone` where what is so is a person

    @property
    def head(self) -> bool:
        return self.genus in HEADS.get(self.pos, ())

    @property
    def names(self) -> tuple[str, ...]:
        """The senses, cards and primes it names: genus, trait, the shape's,
        the relations'; for NSM lines, what they name in braces."""
        if self.nsm:
            return tuple(dict.fromkeys(m.split(":")[-1].strip() for line in self.nsm
                                       for m in re.findall(r"\{([^{}]+)\}", line)))
        found = [self.genus] if self.genus and not self.head else []
        found += [self.trait] if self.trait else []
        found += [self.shape[1]] if self.shape[1] else []
        found += [arg for _, arg in self.relations]
        return tuple(dict.fromkeys(found))

    def role_pos(self, name: str) -> str:
        """The part of speech the sense needs a word it names in."""
        if name == self.genus:
            return self.pos
        if name == self.shape[1] and self.shape[0] == "same":
            return self.pos
        for key, arg in ((self.shape[0], self.shape[1]), *self.relations):
            if arg == name and key == "like":       # a noun is like a noun; an adverb, an adjective's way
                return "adj" if self.pos == "adv" else "noun"
            if arg == name:
                return ROLE_POS[key] or self.pos
        return "adj" if name == self.trait else "noun"


@cache
def network() -> dict[str, Sense]:
    """Every sense, in the order of the file."""
    found: dict[str, Sense] = {}
    for r in yamlio.loads(NETWORK.read_text(encoding="utf-8")):
        if "id" not in r:
            continue
        pos = r["pos"]
        rels = tuple((k, str(r[k])) for k in RELATIONS[pos] if k in r)
        shape = next(((k, str(r[k])) for k in SHAPES[pos] if k in r), ("", ""))
        found[r["id"]] = Sense(r["id"], pos, r.get("area", ""), str(r.get("is", "")),
                               str(r.get("trait", "")), rels, shape, tuple(r.get("nsm") or ()),
                               str(r.get("by", "")), str(r.get("who", "")))
    return found


@dataclass(frozen=True, slots=True)
class Word:
    id: str
    word: str                     # as a definition record quotes it
    gender: str = ""              # its agreement: m, f, n; `pl` for a noun with no singular
    forms: tuple[tuple[str, str], ...] = ()
    what: str = ""                # a thing as «Що таке {what}?» says it
    about: str = ""               # as «Розкажи про {about}» says it
    prime: bool = False           # a prime's exponent: said plainly, in no braces
    before: bool = False          # an adjective said before its noun (French «grand»)
    lines: tuple[str, ...] = ()   # a sense of NSM lines: the language's lines
    animate: bool = False         # a noun asked of with «хто», «кого»
    mass: bool = False            # a noun said with no plural: "copper", "information"
    obj: str | None = None        # a verb's object frame: «комусь», "someone"; "" for none

    def form(self, key: str) -> str:
        forms = dict(self.forms)
        if key in forms:
            return forms[key]
        if key.startswith("sg.") and self.gender == "pl" and "pl." + key[3:] in forms:
            return forms["pl." + key[3:]]           # «двері»: no singular, the plural serves
        if not forms:
            return self.word
        raise KeyError(f"{self.id}: no form {key} of «{self.word}»")


@cache
def words(code: str) -> dict[str, Word]:
    """The language's words of the senses and of what they name."""
    # `NSM_SENSES_DIR`: a folder of `<code>.yaml` files to read instead,
    # as `python -m nsm.lexicon.forms --check` writes them
    override = Path(os.environ.get("NSM_SENSES_DIR", "")) / f"{code}.yaml"
    path = override if os.environ.get("NSM_SENSES_DIR") and override.exists() else LANGS / code / "senses.yaml"
    if not path.exists():
        return {}
    found = {}
    for r in yamlio.loads(path.read_text(encoding="utf-8")):
        found[r["id"]] = Word(r["id"], r["word"], r.get("gender", ""),
                              tuple((r.get("forms") or {}).items()),
                              r.get("what", ""), r.get("about", ""), bool(r.get("prime")),
                              bool(r.get("before")), tuple(r.get("lines") or ()),
                              bool(r.get("animate")), bool(r.get("mass")),
                              None if r.get("obj") is None else str(r["obj"]))
    return found


@cache
def templates(code: str) -> dict:
    """The `senses` section of the language's grammar."""
    grammar = yamlio.loads((LANGS / code / "grammar.yaml").read_text(encoding="utf-8"))[0]
    return grammar.get("senses", {})


def literal(code: str, template: str) -> list[str]:
    """The cards a template names by their id: {make:pres.3pl}."""
    tables = templates(code).get("tables", {})
    return [m.group(1) for m in SLOT.finditer(template)
            if m.group(1) not in ROLES and m.group(1) not in tables]


def every_template(node) -> list[str]:
    if isinstance(node, str):
        return [node]
    if isinstance(node, dict):
        return [t for k, v in node.items() if k not in ("tables", "classes") for t in every_template(v)]
    return []


class Missing(Exception):
    """A language lacks a word or a form a line needs."""


def klass(code: str, word: Word, number: str) -> str:
    """The agreement class a word agreeing with this one takes."""
    classes = templates(code)["classes"][number]
    gender = word.gender or "n"
    if gender not in classes:
        raise Missing(f"{code}: no agreement class for «{word.word}» ({gender}, {number})")
    return classes[gender]


def key_of(code: str, spec: str, roles: dict[str, str]) -> str:
    """A slot's form key: `@R.<number>.<rest>` agrees with the role R."""
    if not spec.startswith("@"):
        return spec
    other, number, *rest = spec[1:].split(".")
    found = klass(code, word_of(code, roles[other]), number)
    return ".".join([found, *rest])


def word_of(code: str, sense: str) -> Word:
    table = words(code)
    if sense not in table:
        raise Missing(f"{code}: no word for {sense}")
    return table[sense]


# one slot, or a verb's object slot right before or after one of the
# verb's forms, which the object takes its place in
FILLED = re.compile(r"\{(?P<ob>\w+):obj\} \{(?P=ob):(?P<fb>[^{}]*)\}"
                    r"|\{(?P<va>\w+):(?P<fa>[^{}]*)\} \{(?P=va):obj\}"
                    r"|\{(?P<role>\w+)(?::(?P<spec>[^{}]*))?\}")


def fill(code: str, template: str, roles: dict[str, str], plain: bool = False) -> str:
    """A template's slots filled: a sense or card in braces, in its form for
    the slot, or with no braces where `plain`; a table's word by the
    agreement it asks; a verb's object (`{X:obj}`) in no braces, or nothing."""
    tables = templates(code).get("tables", {})
    clitics = set(templates(code).get("clitics", ()))

    def named(role: str) -> str:
        sense = roles.get(role) if role in ROLES else role
        if not sense:
            raise Missing(f"{code}: no {role} for «{template}»")
        return sense

    def said(sense: str, form: str) -> str:
        if word_of(code, sense).prime or plain:
            return form
        return "{" + (form if form == sense else f"{form}:{sense}") + "}"

    def verb(role: str, spec: str) -> tuple[str, str, str]:
        """The verb's id, its form for the slot and its object."""
        sense = named(role)
        word = word_of(code, sense)
        key = key_of(code, spec, roles)
        try:
            form = word.form(key) if key else word.word
        except KeyError as e:
            raise Missing(str(e)) from None
        return sense, form, word.obj or ""

    def before(role: str, spec: str) -> str:
        """The object, then the verb: a clitic of its form goes first
        («sich an etwas erinnert», «się czymś cieszy»)."""
        sense, form, obj = verb(role, spec)
        if not obj:
            return said(sense, form)
        words = form.split()
        if len(words) > 1 and words[0] in clitics:
            return f"{words[0]} {obj} " + said(sense, " ".join(words[1:]))
        if len(words) > 1 and words[-1] in clitics:
            return f"{words[-1]} {obj} " + said(sense, " ".join(words[:-1]))
        return f"{obj} " + said(sense, form)

    def after(role: str, spec: str) -> str:
        """The verb, then the object: before the tail after «~» of its form
        («stellt etwas her»)."""
        sense, form, obj = verb(role, spec)
        if not obj:
            return said(sense, form)
        if "~" in form:
            finite, _, tail = form.partition("~")
            return said(sense, f"{finite.strip()} {obj} {tail.strip()}")
        return said(sense, form) + f" {obj}"

    def slot(role: str, spec: str) -> str:
        if spec == "obj":
            return word_of(code, named(role)).obj or ""
        key = key_of(code, spec, roles)
        if role in tables:
            if key not in tables[role]:
                raise Missing(f"{code}: no {key} in the table {role}")
            # a word may say its own: Spanish «el agua», «un hacha»
            if spec.startswith("@"):
                own = dict(word_of(code, roles[spec[1:].split(".")[0]]).forms)
                if f"{role}.{key}" in own:
                    return own[f"{role}.{key}"]
            return tables[role][key]
        sense, form, _ = verb(role, spec)
        return said(sense, form)

    def one(m: re.Match) -> str:
        if m.group("ob"):
            return before(m.group("ob"), m.group("fb"))
        if m.group("va"):
            return after(m.group("va"), m.group("fa"))
        return slot(m.group("role"), m.group("spec") or "")
    text = FILLED.sub(one, template)
    if ":obj}" in template:      # a verb that says no object leaves no gap
        text = re.sub(r" +([,.])", r"\1", " ".join(text.split()))
    return text


def same_stem(a: str, b: str) -> bool:
    """Whether two words share a stem: their first letters, marks aside,
    four of them or all but the last of the shorter. «повільно» and
    «повільний», «légèrement» and «léger», "student" and "study"; not
    «раніше» and «попередній»."""
    def plain(word: str) -> str:
        word = word.lower().removeprefix("to ")
        return "".join(ch for ch in unicodedata.normalize("NFD", word)
                       if not unicodedata.combining(ch))
    a, b = plain(a), plain(b)
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return n >= max(3, min(4, min(len(a), len(b)) - 1))


def pick(node, *keys: str):
    """A template, or the first of `keys` a dict of variants has, or `any`."""
    if isinstance(node, str):
        return node
    for key in (*keys, "any"):
        if key in node:
            return node[key]
    raise Missing(f"no variant {keys} in {sorted(node)}")


def picked(node, *keys: str) -> str:
    """The template of a tree of variants, `keys` chosen at every level."""
    while isinstance(node, dict):
        node = pick(node, *keys)
    return node


def framed(code: str, verb: str) -> tuple[str, ...]:
    """`obj` where the verb says its own object, for the variant that says it."""
    word = words(code).get(verb)
    return ("obj",) if word is not None and word.obj is not None else ()


def lines_of(code: str, sense: Sense) -> tuple[str, ...]:
    """The sense's definition in the language, braces kept."""
    if sense.nsm:
        if code == "en":
            return sense.nsm
        lines = word_of(code, sense.id).lines
        if len(lines) != len(sense.nsm):
            raise Missing(f"{code}: {sense.id} has {len(lines)} lines, English {len(sense.nsm)}")
        return lines
    t = templates(code)[sense.pos]
    roles = {"G": sense.genus, "A": sense.trait, "W": sense.id}
    shape, arg = sense.shape
    # "in a quick way" defines "quickly" only where the adverb is said with
    # the adjective's own stem: «повільно» is «повільним способом», but
    # «раніше» is no «попереднім способом»
    if shape == "like" and not same_stem(word_of(code, sense.id).word, word_of(code, arg).word):
        raise Missing(f"{code}: «{word_of(code, sense.id).word}» is no way of «{word_of(code, arg).word}»")
    if shape:
        # "…when someone helps someone"; "how brave someone is"
        keys = framed(code, arg) + ((sense.who,) if sense.who else ())
        return (fill(code, picked(t[shape], *keys), {**roles, "X": arg}),)
    if sense.pos == "noun":
        rels = list(sense.relations)
        head = sense.genus if sense.head else "kind"
        if head == "part":
            if not rels or rels[0][0] != "of":
                raise ValueError(f"{sense.id}: a part names first what it is a part of")
            (_, whole), *rels = rels
            roles["X"] = whole
        trait = word_of(code, sense.trait) if sense.trait else None
        if head == "kind" and trait:
            first = pick(t["head"]["trait"], "before" if trait.before else "after")
        elif not trait and rels and isinstance(t["head"][head], dict) and rels[0][0] in t["head"][head]:
            # a head that says its first relation with it: "someone who
            # reads", not "someone. This someone reads"
            (rel, roles["X"]), *rels = rels
            first = picked(t["head"][head][rel], *framed(code, roles["X"]))
        else:
            node = t["head"][head]
            keys = (("before",) if trait and trait.before else ()) + (("trait",) if trait else ())
            first = pick(node, *keys)
        out = [fill(code, first, roles)]
        own = words(code).get(sense.id)
        genus = words(code).get(sense.genus) if head == "kind" else None
        for rel, arg in rels:
            other = words(code).get(arg)
            # "people make it from wood", not "things of this kind", of
            # paper; «піску», not «пісків»: a mass noun's singular; «їжу
            # цього виду», not «їжі», of a genus with no plural
            keys = (framed(code, arg)
                    + (("mass",) if own is not None and own.mass else ())
                    + (("mass_arg",) if other is not None and other.mass else ())
                    + (("mass_genus",) if genus is not None and genus.mass else ())
                    + (("in_form",) if other is not None and "in" in dict(other.forms) else ()) + (head,))
            out.append(fill(code, picked(t["lines"][rel], *keys), {**roles, "X": arg}))
        return tuple(out)
    if sense.pos == "verb":
        rels = dict(sense.relations)
        how = "how" if "how" in rels else "what" if "what" in rels else "none"
        group = t["head"][sense.genus] if sense.head else t["kind"]
        if sense.by and sense.by in group:         # «щось повільно тече», not «хтось»
            group = group[sense.by]
        # «хтось раптом бере щось»: the genus's own object
        keys = framed(code, sense.genus) if not sense.head else ()
        return (fill(code, picked(pick(group, how), *keys), {**roles, "X": rels.get(how, "")}),)
    raise Missing(f"{sense.id}: a {sense.pos} with no shape")


# the area of a sense that names none and names nothing with one; never
# `frames`, the operators, whose small cards are a level of their own
AREA = {"noun": "things", "verb": "work", "adj": "shape", "adv": "time"}


def area_of(sense: Sense, areas: dict[str, str], seen: frozenset[str] = frozenset()) -> str:
    """Its own area, or the first of what it names that has one: its
    genus, then the cards and senses it names; by its part of speech last."""
    if sense.area and sense.area != "frames":
        return sense.area
    for name in sense.names:
        if name in seen:
            continue
        found = (area_of(network()[name], areas, seen | {sense.id}) if name in network()
                 else areas.get(name, ""))
        if found and found != "frames":
            return found
    return AREA[sense.pos]


def said(code: str, sense: Sense) -> tuple[str, ...] | None:
    """The sense's lines in the language, or None where it lacks a word."""
    try:
        return lines_of(code, sense)
    except Missing:
        return None


def cards(areas: dict[str, str], drafts: frozenset[str] = frozenset()) -> list[dict]:
    """A card record (`nsm/concepts/<area>.yaml`) for every sense English
    can say: its id, its area or its genus's (`areas`: the hand-written
    cards'), its English lines. A sense may explicate a card that is only
    a draft (`drafts`), never one written by hand."""
    found = []
    for s in network().values():
        lines = said("en", s)
        area = area_of(s, areas)
        if lines and area and (s.id not in areas or s.id in drafts):
            found.append({"id": s.id, "area": area, "explication": list(lines)})
    return found


@cache
def definitions(code: str) -> tuple[dict, ...]:
    """The language's definitions of the senses, as `definitions.yaml`
    records: `id`, `word`, `lines`, `what`, `about`; English says the
    card's own lines. A sense the language cannot say is left out."""
    table = words(code)
    found = []
    for s in network().values():
        if s.id not in table or said("en", s) is None:
            continue
        lines = said(code, s)
        if lines is None:
            continue
        w = table[s.id]
        r = {"id": s.id, "word": w.word, "senses": True}
        if code != "en":
            r["lines"] = list(lines)
        if w.what:
            r["what"] = w.what
        if w.about:
            r["about"] = w.about
        found.append(r)
    return tuple(found)


def problems(code: str, only: frozenset[str] | None = None) -> list[str]:
    """What keeps a language from saying its senses as English does: a
    sense it cannot say, a line that names other cards than the English
    one, a word outside its NSM, a word two cards share."""
    from nsm.core import meaning
    found = []
    words_of_cards: dict[str, str] = {}
    for r in meaning.source(code):
        if "id" in r and not r.get("senses"):
            words_of_cards[r["word"].lower()] = r["id"]
    for s in network().values():
        english = said("en", s)
        if english is None or (only is not None and s.id not in only):
            continue
        if s.id not in words(code):        # left out of the language, never said
            found.append(f"{s.id}: {code}: no word for {s.id}")
            continue
        try:
            mine = lines_of(code, s)
        except Missing as e:
            found.append(f"{s.id}: {e}")
            continue
        for line, theirs in zip(mine, english):
            names = sorted(m.split(":")[-1] for m in re.findall(r"\{([^{}]+)\}", line))
            wanted = sorted(m.split(":")[-1] for m in re.findall(r"\{([^{}]+)\}", theirs))
            if names != wanted:
                found.append(f"{s.id}: «{line}» names {names}, English {wanted}")
            if code != "en" and (bad := meaning.outside(code, line)):
                found.append(f"{s.id}: not the language's NSM: {', '.join(bad)} — «{line}»")
    # a word two senses share, in any part, or a sense and a card
    said_by: dict[str, list[str]] = {}
    for s in network().values():
        if s.id in words(code) and said("en", s) is not None:
            said_by.setdefault(words(code)[s.id].word.lower(), []).append(s.id)
    for word, ids in said_by.items():
        others = [i for i in ids] + ([words_of_cards[word]] if word in words_of_cards else [])
        for i in ids:
            if len(others) > 1 and (only is None or i in only):
                found.append(f"{i}: «{word}» is the word of {', '.join(o for o in others if o != i)} too")
    return found


def main() -> None:
    import argparse
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="print the definitions of the senses")
    parser.add_argument("--lang", default="uk")
    parser.add_argument("--check", action="store_true",
                        help="print only what keeps the language from saying a sense")
    args = parser.parse_args()
    if args.check:
        found = problems(args.lang)
        print("\n".join(found) or "no problems")
        return
    for s in network().values():
        try:
            print(f"{s.id}: " + " / ".join(lines_of(args.lang, s)))
        except Missing as e:
            print(f"{s.id}: MISSING {e}")


if __name__ == "__main__":
    main()
