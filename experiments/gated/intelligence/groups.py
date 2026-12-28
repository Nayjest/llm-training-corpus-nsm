"""Balanced, parallel three-way counterfactuals. No model dependencies."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

LANGS = ("en", "es", "pl", "uk")
LABELS = ("yes", "no", "unknown")
RELATIONS = ("equal", "above", "below")
ANSWERS = {
    "en": ("Yes.", "No.", "Unknown."),
    "es": ("Sí.", "No.", "No se sabe."),
    "pl": ("Tak.", "Nie.", "Nie wiadomo."),
    "uk": ("Так.", "Ні.", "Невідомо."),
}


@dataclass(frozen=True)
class Wording:
    rule: str
    fact: str
    choice: str
    questions: tuple[str, str, str]
    instruction: str


TRAIN = {
    "en": Wording(
        "Each card bears exactly one number.", "Card {} bears {}.",
        "Exactly one card was drawn, either {} or {}.",
        ("Is the number on the drawn card {}?", "Is the number on the drawn card greater than {}?",
         "Is the number on the drawn card less than {}?"),
        "Answer Yes if true for both cards, No if false for both, Unknown otherwise."),
    "es": Wording(
        "Cada tarjeta lleva un solo número.", "La tarjeta {} lleva el {}.",
        "Se sacó una sola tarjeta, la {} o la {}.",
        ("¿Es {} el número de la tarjeta extraída?", "¿Es mayor que {} el número de la tarjeta extraída?",
         "¿Es menor que {} el número de la tarjeta extraída?"),
        "Responde Sí si es cierto en ambos casos, No si es falso en ambos y No se sabe en otro caso."),
    "pl": Wording(
        "Na każdej karcie jest dokładnie jedna liczba.", "Na karcie {} jest liczba {}.",
        "Wylosowano tylko jedną kartę, {} albo {}.",
        ("Czy na wylosowanej karcie jest liczba {}?", "Czy liczba na wylosowanej karcie jest większa niż {}?",
         "Czy liczba na wylosowanej karcie jest mniejsza niż {}?"),
        "Odpowiedz Tak, jeśli to prawda w obu przypadkach, Nie, jeśli fałsz w obu, a w innym razie Nie wiadomo."),
    "uk": Wording(
        "На кожній картці рівно одне число.", "На картці {} число {}.",
        "Витягли лише одну картку, {} або {}.",
        ("Чи на витягнутій картці число {}?", "Чи число на витягнутій картці більше за {}?",
         "Чи число на витягнутій картці менше за {}?"),
        "Відповідай Так, якщо це правда в обох випадках, Ні, якщо в обох хиба, і Невідомо в решті випадків."),
}
TEST = {
    "en": Wording(
        "Every ticket has a single printed number.", "The number printed on ticket {} is {}.",
        "The only ticket I picked was {} or {}.",
        ("Does my ticket show {}?", "Does my ticket show a value above {}?",
         "Does my ticket show a value below {}?"),
        "Give one answer. Always true means Yes. Always false means No. If it depends, say Unknown."),
    "es": Wording(
        "Cada boleto tiene un único número impreso.", "El número impreso en el boleto {} es el {}.",
        "El único boleto que elegí fue el {} o el {}.",
        ("¿Mi boleto tiene el número {}?", "¿Mi boleto tiene un número superior a {}?",
         "¿Mi boleto tiene un número inferior a {}?"),
        "Da una sola respuesta. Si siempre se cumple, di Sí. Si nunca se cumple, di No. Si depende, di No se sabe."),
    "pl": Wording(
        "Każdy los ma jeden wydrukowany numer.", "Los {} ma numer {}.",
        "Mój jedyny los to {} lub {}.",
        ("Czy mój los ma numer {}?", "Czy numer mojego losu przekracza {}?",
         "Czy numer mojego losu jest niższy od {}?"),
        "Podaj jedną odpowiedź. Zawsze prawda to Tak. Zawsze fałsz to Nie. Jeśli to zależy od losu, napisz Nie wiadomo."),
    "uk": Wording(
        "Кожен квиток має єдиний надрукований номер.", "Номер квитка {} дорівнює {}.",
        "Мій єдиний квиток — {} або {}.",
        ("Чи мій квиток має номер {}?", "Чи номер мого квитка перевищує {}?",
         "Чи номер мого квитка нижчий за {}?"),
        "Дай одну відповідь. Якщо завжди правда, пиши Так. Якщо завжди хиба, пиши Ні. Якщо залежить від квитка, пиши Невідомо."),
}


@dataclass(frozen=True)
class Group:
    lang: str
    template: str
    facts: tuple[tuple[str, int], ...]
    relation: str
    target: int
    # In label order. Each pair is the complete set of possible choices.
    choices: tuple[tuple[str, str], ...]

    @property
    def key(self) -> str:
        # Independent of split, language, presentation order and choice sampling.
        return f"{self.relation}/{self.target}/" + ",".join(f"{c}={v}" for c, v in sorted(self.facts))

    def label(self, pair: tuple[str, str]) -> str:
        values = dict(self.facts)

        def holds(x):
            return {"equal": x == self.target, "above": x > self.target, "below": x < self.target}[self.relation]

        return ("no", "unknown", "yes")[sum(holds(values[c]) for c in pair)]

    def prompts(self) -> tuple[str, ...]:
        w = {"train": TRAIN, "test": TEST}[self.template][self.lang]
        facts = " ".join(w.fact.format(*item) for item in self.facts)
        q = w.questions[RELATIONS.index(self.relation)].format(self.target)
        return tuple("\n".join((w.rule, facts, w.choice.format(*pair), q, w.instruction)) for pair in self.choices)

    def rows(self):
        for label, prompt, answer in zip(LABELS, self.prompts(), ANSWERS[self.lang], strict=True):
            yield {**asdict(self), "key": self.key, "label": label, "prompt": prompt, "answer": answer}


def generate(split: str, count: int, seed: int = 17) -> list[Group]:
    """Generate count distinct semantic keys, then realize each in all four languages."""
    if count < 1:
        raise ValueError("count must be positive")
    letters, parity = {"train": ("ABCDEFGHJKLM", 0), "test": ("NPQRSTUVWXYZ", 1)}[split]
    # Interleaved disjoint number pools with both even and odd values in each.
    numbers = [x for x in range(10, 100) if (x // 2) % 2 == parity]
    rng = random.Random(f"{split}/{seed}")
    seen, groups = set(), []
    while len(seen) < count:
        relation = RELATIONS[len(seen) % len(RELATIONS)]
        target = rng.choice(numbers[2:-2])
        if relation == "equal":
            yes, no = [target, target], rng.sample([n for n in numbers if n != target], 2)
        else:
            low = rng.sample([n for n in numbers if n < target], 2)
            high = rng.sample([n for n in numbers if n > target], 2)
            yes, no = (high, low) if relation == "above" else (low, high)
        a, b, c, d = rng.sample(letters, 4)
        facts = list(zip((a, b, c, d), yes + no, strict=True))
        rng.shuffle(facts)
        mixed = (rng.choice((a, b)), rng.choice((c, d)))
        choices = tuple(tuple(rng.sample(pair, 2)) for pair in ((a, b), (c, d), mixed))
        translations = [Group(lang, split, tuple(facts), relation, target, choices) for lang in LANGS]
        group = translations[0]
        if group.key in seen:
            continue
        if tuple(map(group.label, choices)) != LABELS:
            raise ValueError("counterfactual does not determine the intended label")
        seen.add(group.key)
        groups.extend(translations)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=96, help="semantic keys before translation")
    parser.add_argument("--test", type=int, default=48)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", args.train), ("test", args.test)):
        with (args.out / f"{split}.jsonl").open("x", encoding="utf-8") as file:
            for group in generate(split, count, args.seed):
                for row in group.rows():
                    print(json.dumps(row, ensure_ascii=False), file=file)


if __name__ == "__main__":
    main()
