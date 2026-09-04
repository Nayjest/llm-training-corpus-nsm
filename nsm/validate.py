"""Валідація сюжетів: що саме робить текст беззмістовним.

Правила тут не про стиль, а про структуру, тому їх можна перевірити
машиною. Кожне з'явилось після конкретної хиби у виводі.

  dead-step     дія, чиї наслідки нікому далі не потрібні. Саме через це
                виходило «Він рухався. Після цього був близько»: крок
                вставлено, а жоден наступний крок і жодне питання про
                нього не питають.
  dead-fact     факт зачину, якого не вимагає жоден крок — зайве речення.
  repeat        два речення поспіль з тим самим предикатом і тими самими
                учасниками.
  early-pronoun особа з'являється займенником раніше, ніж її назвали.
  unfilled-slot гніздо шаблону лишилось незаповненим.
  short-sentence речення з двох слів — майже завжди порожнє.
  same-sentence  те саме речення двічі в одному тексті.

    python -m nsm.validate              # усі сюжети, усі мови
    python -m nsm.validate --lang uk --scenario give_eat
"""

from __future__ import annotations

import argparse
import random
import sys

from nsm.core.realize import Language
from nsm.core.story import Library, Scenario, generate

SAMPLES = 12          # скільки разів прогнати сюжет, щоб зачепити всі гілки


def dead_steps(scenario: Scenario, actions: dict) -> list[str]:
    """Крок, який можна викинути, і сюжет не зміниться.

    Останній крок — це розв'язка, його наслідків ніхто й не мусить
    читати. Крок без наслідків — чиста розповідь, теж дозволено. Але
    крок посеред сюжету, чиї наслідки далі нікому не потрібні, — це
    два речення ні про що.
    """
    problems = []
    for i, step in enumerate(scenario.steps[:-1]):
        action = actions[step["action"]]
        if not action.add:
            continue
        later = {f[0] for nxt in scenario.steps[i + 1:]
                 for f in actions[nxt["action"]].requires}
        later |= {"at", "knows_where"}      # це читають питання «де» і «чи знає»
        if not any(f[0] in later for f in action.add):
            problems.append(f"dead-step: «{action.id}» — наслідки "
                            f"{[f[0] for f in action.add]} далі не потрібні")
    return problems


def dead_facts(scenario: Scenario, actions: dict) -> list[str]:
    """Початковий факт, якого ніхто не читає й ніхто не промовляє."""
    needed = {f[0] for step in scenario.steps
              for f in actions[step["action"]].requires}
    said = {line["fact"] for line in scenario.opening if "fact" in line}
    said |= {line.get("when", [None])[0] for line in scenario.opening}
    extra = {f[0] for f in scenario.start} - needed - said - {"at", "knows_where"}
    return [f"dead-fact: «{name}» ні на що не впливає" for name in sorted(extra)]


def repeats(scene) -> list[str]:
    out = []
    for before, after in zip(scene.props, scene.props[1:]):
        if before.pred == after.pred and before.args == after.args:
            out.append(f"repeat: «{after.pred}» двічі поспіль")
    return out


def broken_slots(lang: Language, scene) -> list[str]:
    """Гніздо, яке не заповнилось: у тексті лишилась фігурна дужка."""
    text = lang.render(scene, with_questions=False)
    return [f"unfilled-slot: «{text}»"] if "{" in text else []


def thin_text(lang: Language, scene) -> list[str]:
    """Речення, які нічого не додають: закороткі або дослівно повторені."""
    sentences = [s.strip() for s in
                 lang.render(scene, with_questions=False).split(". ") if s.strip()]
    out = []
    for sentence in sentences:
        if len(sentence.split()) < 3:
            out.append(f"short-sentence: «{sentence}»")
    seen = set()
    for sentence in sentences:
        if sentence in seen:
            out.append(f"same-sentence: «{sentence}» двічі")
        seen.add(sentence)
    return out


def early_pronouns(lang: Language, scene) -> list[str]:
    """Займенник раніше за ім'я: читач ще не знає, про кого мова."""
    text = lang.render(scene, with_questions=False)
    names = {form for p in lang.names
             for key, form in p.items() if key != "gender"}
    words = text.replace("«", " ").replace("»", " ").split()
    pronouns = {v for table in ("subj", "obj", "gen", "genp", "dat")
                for v in lang.pronouns.get(table, {}).values()}
    seen_name = False
    for word in words:
        clean = word.strip(".,:!?")
        if clean in names:
            seen_name = True
        elif clean.lower() in pronouns and not seen_name:
            return [f"early-pronoun: «{clean}» перед першим іменем"]
    return []


def check(lang: Language, library: Library, name: str, seed: int) -> list[str]:
    scenario = library.scenarios[name]
    found = dead_steps(scenario, library.actions) + dead_facts(scenario, library.actions)
    rng = random.Random(seed)
    for _ in range(SAMPLES):
        scene = generate(library, rng, name)
        found += (repeats(scene) + early_pronouns(lang, scene)
                  + thin_text(lang, scene) + broken_slots(lang, scene))
    return sorted(set(found))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lang", default="")
    ap.add_argument("--scenario", default="")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    library = Library.load()
    codes = [a.lang] if a.lang else Language.available()
    names = [a.scenario] if a.scenario else list(library.scenarios)
    total = 0
    for code in codes:
        lang = Language.load(code)
        for name in names:
            if not lang.supports(library.scenarios[name], library.actions):
                continue
            problems = check(lang, library, name, a.seed)
            total += len(problems)
            if problems:
                print(f"{code} / {name}")
                for problem in problems:
                    print("   ", problem)
    print("чисто" if not total else f"{total} зауважень")
    raise SystemExit(1 if total else 0)


if __name__ == "__main__":
    main()
