"""Схема, що спирається на означення молекул українського словника.

Мовно-нейтральні сцени — у `story.py`; тут те, чого поки нема іншими
мовами: означення слова як правило, випадок, висновок. Це прямий
показ «зведення нового до відомого»: правило не вигадане, це саме
означення зі словника, тому висновок істинний за побудовою.

    python nsm/defrule.py --n 3 --check
"""
from __future__ import annotations

import argparse
import random
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from nsm.lexicon.model import Kind, Lexicon

ROOT = Path(__file__).resolve().parent


def capitalized(text: str) -> str:
    """Велика перша літера, решта без змін (на відміну від `str.capitalize`)."""
    return text[:1].upper() + text[1:]


@dataclass(frozen=True, slots=True)
class Actor:
    """Учасник: ім'я та рід для узгодження."""

    name: str
    gender: str

    def past(self, verb: str, lex: Lexicon) -> str:
        return lex[verb].agree(self.gender, "past")

    def now(self, verb: str, lex: Lexicon) -> str:
        return lex[verb].agree(self.gender)

    def case(self, features: str, lex: Lexicon) -> str:
        return capitalized(lex[self.name.lower()].form(features))

    @property
    def adj(self) -> str:
        """Закінчення прикметника: «добра» / «добрий»."""
        return "а" if self.gender == "f" else "ий"


@dataclass(frozen=True, slots=True)
class Referent:
    """Те, про що йдеться, з вказівним словом: «ця їжа», «цієї їжі»."""

    lemma: str
    gender: str

    def phrase(self, case: str, lex: Lexicon) -> str:
        """«ця їжа», «цієї їжі», «в цьому домі» — вказівне слово + форма."""
        return f"{lex['цей'].form(f'{self.gender}.{case}')} {lex[self.lemma].form(case)}"

    def nom(self, lex: Lexicon) -> str:
        return self.phrase("nom", lex)

    def gen(self, lex: Lexicon) -> str:
        return self.phrase("gen", lex)

    def acc(self, lex: Lexicon) -> str:
        return self.phrase("acc", lex)

    def past(self, verb: str, lex: Lexicon) -> str:
        return lex[verb].agree(self.gender, "past")


NAMES = {"Іван": "m", "Оля": "f", "Олена": "f", "Тарас": "m", "Марічка": "f",
         "Данило": "m", "Софія": "f", "Петро": "m", "Ганна": "f",
         "Микола": "m", "Оксана": "f", "Андрій": "m"}
ACTORS = [Actor(name, gender) for name, gender in NAMES.items()]


def things(lex: Lexicon) -> list[Referent]:
    """Те, що можна тримати, ховати й віддавати."""
    return [Referent(w.lemma, w.gender) for w in lex.of_class("thing")
            if w.lemma != "щось"]


def places(lex: Lexicon) -> list[Referent]:
    """Конкретні місця; «місце» — такий самий заповнювач, як «щось»."""
    return [Referent(w.lemma, w.gender) for w in lex.of_class("place")
            if w.lemma != "місце"]


@dataclass(slots=True)
class Discourse:
    """Готовий текст схеми з питаннями, відповіді на які знає генератор."""

    pattern: str
    lines: list[str] = field(default_factory=list)
    questions: list[tuple[str, str]] = field(default_factory=list)

    def add(self, *lines: str) -> None:
        self.lines.extend(lines)

    def ask(self, question: str, answer: str) -> None:
        self.questions.append((question, answer))

    @property
    def text(self) -> str:
        return " ".join(self.lines)

    def render(self, with_questions: bool = True) -> str:
        block = self.text
        if with_questions:
            block += "\n" + "\n".join(f"> {q}\n< {a}" for q, a in self.questions)
        return block


@dataclass(frozen=True, slots=True)
class DefRule:
    """Означення молекули, що працює як правило, і його застосування.

    `about_actor` каже, кого стосується висновок: того, хто діяв
    (знайшов — отже знає), чи іншого (сховали — отже він не бачить).
    """

    word: str
    conclusion: str
    question: str
    answer: str
    about_actor: bool


DEF_RULES = [
    DefRule("сховати",
            "{other} не {could} бачити {it_gen}",
            "Чому {other} не {could} бачити {it_gen}?",
            "Бо {actor} {did} {it_acc}.", about_actor=False),
    DefRule("знайти",
            "{actor} {knows}, де {it_nom} є",
            "Чи {knows} {actor}, де {it_nom} є?",
            "Так.", about_actor=True),
]


def definition_rule(lex: Lexicon, rng: random.Random,
                    rule: DefRule | None = None) -> Discourse:
    """Означення як правило, випадок, висновок — «зведення нового до відомого».

    Правило тут не вигадане: це саме означення молекули зі словника,
    тому висновок істинний за побудовою.
    """
    rule = rule or rng.choice(DEF_RULES)
    word = lex[rule.word]
    actor, other = rng.sample(ACTORS, 2)
    it = rng.choice(things(lex))
    subject = actor if rule.about_actor else other
    filled = {
        "actor": actor.name, "other": other.name,
        "did": actor.past(rule.word, lex),
        "could": subject.past("могти", lex),
        "knows": subject.now("знати", lex),
        "it_gen": it.gen(lex), "it_acc": it.acc(lex), "it_nom": it.nom(lex),
    }
    d = Discourse("definition_rule")
    d.add(f"Слово «{word.lemma}» значить {word.rule}.",
          f"{actor.name} {actor.past(rule.word, lex)} {it.acc(lex)}.",
          f"Тому {rule.conclusion.format(**filled)}.")
    d.ask(rule.question.format(**filled), rule.answer.format(**filled))
    return d


PATTERNS = {"definition_rule": definition_rule}


def main() -> None:
    import argparse
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    lex = Lexicon.load()
    rng = random.Random(a.seed)
    layer = max((w.layer for w in lex.of_kind(Kind.MOLECULE)), default=0)
    for _ in range(a.n):
        block = definition_rule(lex, rng).render()
        print(block)
        if a.check:
            bad = lex.check(block, layer)
            print("  [замкнено]" if not bad else f"  [поза шаром: {', '.join(bad)}]")
        print()


if __name__ == "__main__":
    main()
