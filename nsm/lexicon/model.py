"""Модель даних словника: слово, його форми, класи, шар.

Єдине джерело — `words.yaml`, по читабельному блоку на слово:

    - lemma: людина
      kind: prime
      prime: PEOPLE
      classes: [person]
      forms:
        nom: людина
        gen: людини
        dat: людині

Словник крихітний (65 примітивів + ~300 молекул), тому всі форми
виписані наперед, а перевірка замкненості — **точний збіг форми**, а не
лематизація. Зовнішніх залежностей нема, омонімія не плутає: «води»
належить парадигмі «вода», крапка.

    from nsm.lexicon.model import Lexicon
    lex = Lexicon.load()
    lex.check("Хтось хоче щось зробити.", layer=0)   # → [] якщо замкнено
    lex["людина"].form("dat")                        # → «людині»
    lex.of_class("thing")                            # → слова-речі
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

# канонічний порядок ознак у ключі форми: рід і число, далі відмінок,
# час, особа. Завдяки цьому «gen.pl» і «pl.gen» — той самий ключ.
CANON = ["m", "f", "n", "pl",
         "nom", "gen", "dat", "acc", "ins", "loc", "voc",
         "inf", "past", "pres", "fut", "imp", "impers",
         "p1", "p2", "p3"]


def normalize(text: str) -> str:
    """Єдиний апостроф, нижній регістр."""
    return text.replace("’", "'").replace("`", "'").lower()


def canon_key(features: str) -> str:
    """`gen.pl` → `pl.gen`: ознаки в сталому порядку."""
    parts = [p for p in features.split(".") if p]
    return ".".join(sorted(parts, key=lambda p: CANON.index(p)
                           if p in CANON else len(CANON)))


class Kind(str, Enum):
    PRIME = "prime"          # семантичний примітив, шар 0
    MOLECULE = "molecule"    # означене слово, шар ≥ 3
    FUNCTION = "function"    # службове слово, вільне на всіх шарах
    NAME = "name"            # власна назва, вільна на всіх шарах


@dataclass(slots=True)
class Word:
    """Слово словника: чим воно є, до яких класів належить, які має форми."""

    lemma: str
    kind: Kind = Kind.PRIME
    prime: str = ""                              # англійська назва примітива
    group: str = ""                              # група примітивів
    layer: int = PRIME_LAYER
    classes: frozenset[str] = frozenset()        # семантичні класи
    definition: str = ""
    rule: str = ""        # означення як інфінітив: «значить <rule>»
    action: str = ""      # дія світу, яку називає слово — джерело прикладів
    example: str = ""
    source: str = ""                             # звідки взято (LTWF id)
    forms: dict[str, str] = field(default_factory=dict)
    also: tuple[str, ...] = ()   # форми, які лише впізнаємо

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
        """Вільне на будь-якому шарі."""
        return self.kind in (Kind.FUNCTION, Kind.NAME)

    @property
    def gender(self) -> str:
        """Рід для узгодження: m / f / n / pl."""
        for key in self.forms:
            parts = key.split(".")
            if "pl" not in parts:
                for g in ("m", "f", "n"):
                    if g in parts:
                        return g
        return "pl" if self.forms else "m"

    def form(self, features: str = "") -> str:
        """Форма за ознаками; якщо такої нема — сама лема.

        Ознаки можна задавати неповно: `dat` знайде `f.dat`, бо рід
        іменника відомий з парадигми. З кількох підхожих береться та,
        що має найменше зайвих ознак.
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
        """Форма дієслова, узгоджена з підметом 3-ї особи вказаного роду."""
        if tense == "past":
            return self.form("past.pl" if gender == "pl" else f"past.{gender}")
        return self.form(f"{tense}.pl.p3" if gender == "pl" else f"{tense}.p3")

    def is_a(self, semantic_class: str) -> bool:
        return semantic_class in self.classes


@dataclass(slots=True)
class Lexicon:
    """Словник: слова за лемами, індекс форм, багатослівні примітиви."""

    words: dict[str, Word] = field(default_factory=dict)
    phrases: set[str] = field(default_factory=set)       # «може бути», «той самий»
    by_form: dict[str, set[str]] = field(default_factory=dict)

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

    # ---- доступ ------------------------------------------------------------
    def __getitem__(self, lemma: str) -> Word:
        return self.words[normalize(lemma)]

    def __contains__(self, lemma: str) -> bool:
        return normalize(lemma) in self.words

    def of_kind(self, kind: Kind) -> list[Word]:
        return [w for w in self.words.values() if w.kind is kind]

    def of_class(self, semantic_class: str) -> list[Word]:
        """Слова заданого семантичного класу — звідси схеми беруть заповнювачі."""
        return [w for w in self.words.values() if w.is_a(semantic_class)]

    def at_layer(self, layer: int) -> list[Word]:
        return [w for w in self.words.values()
                if w.kind is Kind.MOLECULE and w.layer == layer]

    def allowed(self, layer: int) -> set[str]:
        """Леми, дозволені на шарі: вільні + примітиви + молекули шарів ≤ layer."""
        return {w.lemma for w in self.words.values()
                if w.free or w.kind is Kind.PRIME or w.layer <= layer}

    # ---- перевірка ---------------------------------------------------------
    def check(self, text: str, layer: int) -> list[str]:
        """Слова тексту, недозволені на шарі (у порядку появи, без повторів)."""
        stripped = normalize(text)
        for phrase in sorted(self.phrases, key=len, reverse=True):
            stripped = stripped.replace(phrase, " ")
        ok = self.allowed(layer)
        bad, seen = [], set()
        for token in TOKEN.findall(stripped):
            if token in seen:
                continue
            seen.add(token)
            if self.by_form.get(token, set()) & ok:
                continue
            bad.append(token)
        return bad

    def without_forms(self, layer: int = 99) -> list[str]:
        """Дозволені слова, для яких у словнику нема парадигми."""
        return sorted(lemma for lemma in self.allowed(layer)
                      if not self.words[lemma].forms)
