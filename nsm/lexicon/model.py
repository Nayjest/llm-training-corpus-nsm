"""Dictionary data model: a word, its forms, classes, layer.

The single source is `words.yaml`, one readable block per word:

    - lemma: людина
      kind: prime
      prime: PEOPLE
      classes: [person]
      forms:
        nom: людина
        gen: людини
        dat: людині

The dictionary is tiny (65 primes + ~300 molecules), so all forms are
listed up front, and the closure check is an **exact form match**, not
lemmatization. No external dependencies, and homonymy cannot confuse
it: «води» belongs to the paradigm of «вода», full stop.

    from nsm.lexicon.model import Lexicon
    lex = Lexicon.load()
    lex.check("Хтось хоче щось зробити.", layer=0)   # → [] if closed
    lex["людина"].form("dat")                        # → «людині»
    lex.of_class("thing")                            # → thing words
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from nsm.core import yamlio

ROOT = Path(__file__).resolve().parent
WORDS = ROOT / "words.yaml"
TOKEN = re.compile(r"[а-яґєіїА-ЯҐЄІЇ][а-яґєіїА-ЯҐЄІЇ'’-]*")
PRIME_LAYER = 0

# canonical order of features in a form key: gender and number, then
# case, tense, person. Thanks to this «gen.pl» and «pl.gen» are one key.
CANON = ["m", "f", "n", "pl",
         "nom", "gen", "dat", "acc", "ins", "loc", "voc",
         "inf", "past", "pres", "fut", "imp", "impers",
         "p1", "p2", "p3"]


def normalize(text: str) -> str:
    """One kind of apostrophe, lower case."""
    return text.replace("’", "'").replace("`", "'").lower()


def canon_key(features: str) -> str:
    """`gen.pl` → `pl.gen`: features in a fixed order."""
    parts = [p for p in features.split(".") if p]
    return ".".join(sorted(parts, key=lambda p: CANON.index(p)
                           if p in CANON else len(CANON)))


class Kind(str, Enum):
    PRIME = "prime"          # semantic prime, layer 0
    MOLECULE = "molecule"    # defined word, layer ≥ 3
    FUNCTION = "function"    # function word, free on all layers
    NAME = "name"            # proper name, free on all layers


@dataclass(slots=True)
class Word:
    """A dictionary word: what it is, its classes, and its forms."""

    lemma: str
    kind: Kind = Kind.PRIME
    prime: str = ""                              # English name of the prime
    group: str = ""                              # prime group
    layer: int = PRIME_LAYER
    classes: frozenset[str] = frozenset()        # semantic classes
    definition: str = ""
    rule: str = ""        # definition as an infinitive: «означає <rule>»
    action: str = ""      # world action the word names — example source
    example: str = ""
    source: str = ""                             # where it came from (LTWF id)
    forms: dict[str, str] = field(default_factory=dict)
    also: tuple[str, ...] = ()   # forms we only recognize

    @classmethod
    def from_record(cls, record: dict) -> Word:
        return cls(
            lemma=record["lemma"],
            kind=Kind(record.get("kind", Kind.PRIME.value)),
            prime=record.get("prime", ""),
            group=record.get("group", ""),
            layer=int(record.get("layer", PRIME_LAYER)),
            classes=frozenset(record.get("classes", ())),
            definition=record.get("definition", ""),
            rule=record.get("rule", ""),
            action=record.get("action", ""),
            example=record.get("example", ""),
            source=record.get("source", ""),
            forms={canon_key(k): v for k, v in record.get("forms", {}).items()},
            also=tuple(record.get("also", ())),
        )

    @property
    def free(self) -> bool:
        """Free on any layer."""
        return self.kind in (Kind.FUNCTION, Kind.NAME)

    @property
    def gender(self) -> str:
        """Gender for agreement: m / f / n / pl."""
        for key in self.forms:
            parts = key.split(".")
            if "pl" not in parts:
                for g in ("m", "f", "n"):
                    if g in parts:
                        return g
        return "pl" if self.forms else "m"

    def form(self, features: str = "") -> str:
        """The form for the given features; if there is none, the lemma.

        Features may be partial: `dat` finds `f.dat`, because the noun's
        gender is known from its paradigm. Among several matches, the one
        with the fewest extra features wins.
        """
        if not features:
            for key in ("nom", "m.nom", "f.nom", "n.nom", "inf", "base"):
                if key in self.forms:
                    return self.forms[key]
            return self.lemma
        key = canon_key(features)
        if key in self.forms:
            return self.forms[key]
        wanted = frozenset(key.split("."))
        best: tuple[int, str] | None = None
        for have_key, form in self.forms.items():
            have = frozenset(have_key.split("."))
            if wanted <= have and (best is None or len(have) < best[0]):
                best = (len(have), form)
        return best[1] if best else self.lemma

    def agree(self, gender: str, tense: str = "pres") -> str:
        """Verb form agreeing with a 3rd-person subject of the given gender."""
        if tense == "past":
            return self.form("past.pl" if gender == "pl" else f"past.{gender}")
        return self.form(f"{tense}.pl.p3" if gender == "pl" else f"{tense}.p3")

    def is_a(self, semantic_class: str) -> bool:
        return semantic_class in self.classes


@dataclass(slots=True)
class Lexicon:
    """Dictionary: words by lemma, a form index, multi-word primes.

    Read-only once loaded: `allowed` and `check` keep what they compute
    per layer — a release checks about a million texts."""

    words: dict[str, Word] = field(default_factory=dict)
    phrases: set[str] = field(default_factory=set)       # «може бути», «той самий»
    by_form: dict[str, set[str]] = field(default_factory=dict)
    _allowed: dict[int, frozenset[str]] = field(default_factory=dict, repr=False, compare=False)
    _longest_first: list[str] = field(default_factory=list, repr=False, compare=False)

    @classmethod
    def load(cls, root: Path = ROOT) -> Lexicon:
        lex = cls()
        for record in yamlio.loads((root / "words.yaml").read_text(encoding="utf-8")):
            word = Word.from_record(record)
            lex.words[word.lemma] = word
            lex.by_form.setdefault(word.lemma, set()).add(word.lemma)
            for form in (*word.forms.values(), *word.also):
                lex.by_form.setdefault(form, set()).add(word.lemma)
        lex._read_phrases(root / "sources" / "primes.tsv")
        return lex

    def _read_phrases(self, path: Path) -> None:
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            _, uk, allolexes, _ = line.split("\t")
            for word in [uk] + [a for a in allolexes.split("; ") if a]:
                if " " in word:
                    self.phrases.add(normalize(word))

    # ---- access ------------------------------------------------------------
    def __getitem__(self, lemma: str) -> Word:
        return self.words[normalize(lemma)]

    def __contains__(self, lemma: str) -> bool:
        return normalize(lemma) in self.words

    def of_kind(self, kind: Kind) -> list[Word]:
        return [w for w in self.words.values() if w.kind is kind]

    def of_class(self, semantic_class: str) -> list[Word]:
        """Words of a semantic class — where schemas get their fillers."""
        return [w for w in self.words.values() if w.is_a(semantic_class)]

    def at_layer(self, layer: int) -> list[Word]:
        return [w for w in self.words.values()
                if w.kind is Kind.MOLECULE and w.layer == layer]

    def allowed(self, layer: int) -> frozenset[str]:
        """Lemmas allowed on a layer: free + primes + molecules of ≤ layer."""
        if layer not in self._allowed:
            self._allowed[layer] = frozenset(
                w.lemma for w in self.words.values()
                if w.free or w.kind is Kind.PRIME or w.layer <= layer)
        return self._allowed[layer]

    # ---- checking ----------------------------------------------------------
    def check(self, text: str, layer: int, also: frozenset[str] = frozenset()) -> list[str]:
        """Text words not allowed on the layer (in order, without repeats);
        `also` — forms allowed besides, such as the words of the world's
        objects in a dictionary example (`nsm.lexicon.examples`)."""
        stripped = normalize(text)
        if len(self._longest_first) != len(self.phrases):
            self._longest_first = sorted(self.phrases, key=len, reverse=True)
        for phrase in self._longest_first:
            stripped = stripped.replace(phrase, " ")
        ok = self.allowed(layer)
        bad, seen = [], set()
        for token in TOKEN.findall(stripped):
            if token in seen:
                continue
            seen.add(token)
            if token in also or self.by_form.get(token, set()) & ok:
                continue
            bad.append(token)
        return bad

    def without_forms(self, layer: int = 99) -> list[str]:
        """Allowed words that have no paradigm in the dictionary."""
        return sorted(lemma for lemma in self.allowed(layer)
                      if not self.words[lemma].forms)
