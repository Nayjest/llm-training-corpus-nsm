"""Inventory before sampling. A slot in a scenario is not a fact about the world."""

from __future__ import annotations

from collections import Counter, defaultdict
import re
from dataclasses import dataclass, field
from functools import cache

from nsm.core import application, infer, meaning, names, vocabulary, words, yamlio
from nsm.core.realize import Language
from nsm.lexicon import senses


def prime_keys():
    aliases = {"THE SAME": "same", "DON'T WANT": "unwant", "WORDS": "word",
               "BE (SOMEWHERE)": "location", "THERE IS": "exists",
               "BE (SOMEONE/SOMETHING)": "identity", "(IS) MINE": "mine",
               "A LONG TIME": "long_time", "A SHORT TIME": "short_time",
               "FOR SOME TIME": "some_time"}
    return {p: aliases.get(p, p.lower()) for p in meaning.concepts().primes}


@dataclass(frozen=True, slots=True)
class Fact:
    source: str
    domain: str
    relation: str
    subject: str
    value: str

    @property
    def key(self):
        return "/".join((self.source, self.relation, self.subject, self.value))


@dataclass
class Inventory:
    lang: Language
    labels: dict[str, str] = field(default_factory=dict)
    facts: list[Fact] = field(default_factory=list)
    catalog: dict = field(default_factory=dict)
    groups: dict[str, list[str]] = field(default_factory=dict)
    membership: set[tuple] = field(default_factory=set)
    blocked: dict[str, str] = field(default_factory=dict)
    passages: dict[str, tuple[str, ...]] = field(default_factory=dict)
    dependencies: dict[str, tuple] = field(default_factory=dict)
    forms: dict[tuple, list] = field(default_factory=lambda: defaultdict(list))
    paths: dict[tuple, set] = field(default_factory=lambda: defaultdict(set))
    inverse: dict[tuple, set] = field(default_factory=lambda: defaultdict(set))
    years: set[str] = field(default_factory=set)
    filters: dict[tuple, set] = field(default_factory=lambda: defaultdict(set))

    def label(self, key, value):
        if value:
            self.labels[key] = value
        return key

    def add(self, source, domain, relation, subject, value, reason=""):
        if relation in ("not", "opposite"):
            # Use a reading specific to this contrast without changing a
            # prime, e.g. the noun "truth", in unrelated questions.
            words = self.lang.access.get("antonyms", {})
            if value in words:
                value = self.label("antonym:" + value, words[value])
        fact = Fact(source, domain, relation, subject, str(value))
        self.facts.append(fact)
        if reason:
            self.blocked[fact.key] = reason
            return fact
        if relation in self.lang.access["filter"]:
            self.filters[relation, str(value)].add(subject)
        if relation in ("is", "part"):
            self.paths[relation, subject].add(value)
            self.inverse[relation, value].add(subject)
        if relation == "year_of":
            self.years.add(str(value))
        return fact

    def group(self, domain, key, members, source="sets"):
        ids = self.groups.setdefault(key, [])
        for member in members:
            if (key, member) not in self.membership:
                self.membership.add((key, member))
                ids.append(member)
                self.add(source, domain, "member", member, key)


@cache
def objects():
    return yamlio.loads((infer.FOLDER.parent / "objects.yaml").read_text(encoding="utf-8"))


def definitions(db):
    lang = db.lang
    data = infer.domain("access")
    c = meaning.concepts()
    entries = {(e.id, e.index): e for e in (*meaning.entries(lang.code), *meaning.deeper_entries(lang.code))}
    db.catalog["cards"] = list(c.cards)
    db.catalog["areas"] = list(c.areas)
    db.catalog["senses"] = list(senses.network())
    db.catalog["primes"] = list(c.primes)
    db.catalog["prime_keys"] = prime_keys()
    db.catalog["world"] = list(c.world)
    for k, card in c.cards.items():
        source = "sense" if k in senses.network() else "card"
        for index, variant in enumerate([card, *c.deeper.get(k, [])]):
            ident = f"def:{k}:{index}"
            e = entries.get((k, index))
            reason = ""
            if not variant.explication:
                reason = "no explication"
            elif not e:
                reason = "no local definition"
            else:
                db.label(k, e.word)
                db.label(ident, meaning.sentences(lang, e.lines))
                db.dependencies[ident] = tuple(dict.fromkeys(
                    part for line in e.lines for part in meaning.molecules(line)))
                for line in e.lines:
                    for part, ending in re.findall(r"\{([^{}]+)\}(\w*)", line):
                        form, _, key = part.partition(":")
                        # A suffix may be outside the braces. Euphony may
                        # also move a clitic to the front of a verb.
                        variants = [form + ending]
                        if other := lang.access.get("variants", {}).get(form):
                            variants.append(other)
                        if " " in form and form.split()[-1] in lang.access.get("mobile", ()):
                            stem, clitic = form.rsplit(" ", 1)
                            variants.append(clitic + " " + stem)
                        for spelling in variants:
                            hit = re.search(r"(?<!\w)" + re.escape(spelling) + r"(?!\w)", db.labels[ident], re.I)
                            if hit:
                                db.forms[ident, key or form].append(hit.group())
                                break
                for j, word in enumerate(e.also):
                    key = db.label(f"alias:{k}:{j}", word)
                    db.add("alias", card.area, "synonym", key, k, "unverified variant")
            db.add(source if not index else "deeper", card.area, "meaning", k, ident, reason)
            for part in dict.fromkeys(p for line in variant.explication for p in meaning.molecules(line)):
                db.add("mention", card.area, "usage", part, ident, reason)
    for i, pair in enumerate(vocabulary.synonyms(lang.code)):
        db.add("same", "language", "synonym", db.label(f"same:{i}", pair.word),
               db.label(f"target:{i}", pair.arg), "unverified variant")
    for k, sense in senses.network().items():
        db.group("language", sense.pos, [k], "pos")
        if k not in c.cards:
            db.add("sense", "language", "meaning", k, f"def:{k}:0", "outside card graph")
        edges = [("is", sense.genus), ("trait", sense.trait), sense.shape, *sense.relations]
        for r, b in edges:
            if not b:
                continue
            if r == "is" and sense.head:
                b = "head_" + b
            if r == "of" and sense.genus == "part":
                r = "part"
            if r == "like" and sense.pos == "adv":
                r = "manner"
            a = k
            if r == "in" and sense.genus != "place":
                a, b = b, a
            reason = ""
            if r == "same" and k not in data["synonyms"]:
                reason = "unverified variant"
            if (r == "is" and b in data["generic"]) or [r, a, b] in data["omit"]:
                reason = "generic gloss"
            db.add("network", c.cards[k].area if k in c.cards else "language", r, a, b, reason)


def lexical_limits(db):
    for f in db.facts:
        if f.source == "network" and db.labels.get(f.subject) == db.labels.get(f.value):
            db.blocked.setdefault(f.key, "same local spelling on both sides")
        if f.source == "pos":
            word = db.labels.get(f.subject, "")
            if "def:" + f.subject + ":0" not in db.labels:
                db.blocked[f.key] = "no local definition"
            elif " " in word and f.value != "verb":
                db.blocked[f.key] = "phrase, not a single part of speech"
        if f.relation == "usage":
            if "def:" + f.subject + ":0" not in db.labels:
                db.blocked.setdefault(f.key, "no local definition")
            elif not db.forms.get((f.value, f.subject)):
                db.blocked.setdefault(f.key, "contracted form")


def passages(db):
    lang = db.lang
    heads = words.headwords(lang)
    for source in ("clues", "practice", "unseen", "scenes"):
        for i, group in enumerate(application.groups(source)):
            options = []
            for key in group:
                label = db.labels.get(key) if source == "scenes" else heads.get(key)
                subject = db.label(f"role:{source}:{key}", label)
                options.append(subject)
                texts = lang.application[key]["scenes"] if source == "scenes" else [lang.words[source][key]]
                for j, text in enumerate(texts):
                    b = db.label(f"scene:{source}:{key}:{j}", text)
                    db.add(source, "usage", "scene", subject, b,
                           "reserved passage" if source == "unseen" else "")
            for subject in options:
                db.passages[subject] = tuple(options)


def people(db):
    lang = db.lang
    for i, pool in enumerate(names.pools(lang)):
        given = {n["name"] for by_gender in (pool.first, pool.rare) for ns in by_gender.values() for n in ns}
        given.update(n["name"] for n in (lang.held_names if i else lang.names))
        family = {n["name"] for row in pool.families for n in row.values()}
        for key, values in (("names", given), ("surnames", family)):
            if i:
                db.catalog["held_" + key] = sorted(values)
            else:
                db.group("names", key, (db.label(f"{key}:{w}", w) for w in sorted(values)), "names")
    db.catalog["rare_names"] = sorted({n["name"] for ns in names.pools(lang)[0].rare.values() for n in ns})


def resources(db):
    lang = db.lang
    db.catalog["objects"] = list(lang.objects)
    db.catalog["verbs"] = list(lang.verbs)
    db.catalog["properties"] = list(lang.properties)
    db.catalog["forms"] = list(senses.words(lang.code))
    for entry in objects():
        key = entry["object"]
        if key in lang.objects:
            db.labels.setdefault(key, lang.objects[key].get("nom", ""))
        for r, relation in (("kind", "is"), ("use", "for")):
            if r in entry:
                db.add("objects", "things", relation, key, entry[r])
        for color in entry.get("colors", ()):
            db.add("objects", "looks", "color", key, color)
    for i, row in enumerate(lang.words["named_for"]):
        db.add("named_for", "language", "purpose", db.label(f"word:{i}", row["word"]),
               db.label(f"purpose:{i}", row["for"]))
    for letter in lang.words["alphabet"] + lang.words["vowels"]:
        db.label("letter:" + letter, letter)
    for group in ("alphabet", "vowels"):
        db.group("language", group, ("letter:" + x for x in lang.words[group]), "letters")
    for domain in ("geography", "science", "measure", "relation"):
        for rule, data in infer.domain(domain)["rules"].items():
            db.catalog[f"{domain}.{rule}"] = list(data.items()) if isinstance(data, dict) else list(data)


def inventory(lang):
    from .special import specialize
    db = Inventory(Language.load(lang.code))
    definitions(db)
    passages(db)
    people(db)
    resources(db)
    specialize(db)
    lexical_limits(db)
    if apostrophe := lang.access.get("apostrophe"):
        for key, text in db.labels.items():
            db.labels[key] = text.replace("’", apostrophe)
        for key, forms in db.forms.items():
            db.forms[key] = [word.replace("’", apostrophe) for word in forms]
    return db


def census(db):
    return {"catalog": {k: len(v) for k, v in db.catalog.items()},
            "sources": dict(Counter(f.source for f in db.facts)),
            "relations": dict(Counter(f.relation for f in db.facts)),
            "domains": dict(Counter(f.domain for f in db.facts)),
            "blocked": dict(Counter(db.blocked.values()))}
