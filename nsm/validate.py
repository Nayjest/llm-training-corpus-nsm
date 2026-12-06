"""Scenario validation: what exactly makes the text meaningless.

The rules here are about structure, not style, so a machine can check
them. Each one appeared after a specific flaw in the output.

  dead-step     an action whose effects nothing later needs. This is what
                produced «Він рухався. Після цього був близько»: the step
                was inserted, but no later step and no question asks
                about it.
  dead-fact     an opening fact no step requires — a redundant sentence.
  repeat        two sentences in a row with the same predicate and the
                same participants.
  early-pronoun a person appears as a pronoun before being named.
  unfilled-slot a template slot was left unfilled.
  short-sentence a one-word sentence — a participant went missing.
                «Тарас зрадів» is a sentence; «Пішла» is not.
  same-sentence  the same sentence twice in one text.

    python -m nsm.validate              # all scenarios, all languages
    python -m nsm.validate --lang uk --scenario give_eat
"""

from __future__ import annotations

import argparse
import random
import re
import sys

from nsm.core.realize import Language
from nsm.core.story import Library, Scenario, generate

SAMPLES = 12          # how many runs per scenario to hit every branch


def dead_steps(scenario: Scenario, actions: dict) -> list[str]:
    """A step that can be dropped without changing the scenario.

    The last step is the resolution; nobody has to read its effects. A
    step with no effects is pure narration, also allowed. But a step in
    the middle of a scenario whose effects nothing later needs is two
    sentences about nothing.
    """
    problems = []
    for i, step in enumerate(scenario.steps[:-1]):
        action = actions[step["action"]]
        if not action.add:
            continue
        later = {f[0] for nxt in scenario.steps[i + 1:]
                 for f in actions[nxt["action"]].requires}
        later |= {"at", "knows_where"}      # read by "where"/"knows" questions
        if not any(f[0] in later for f in action.add):
            problems.append(f"dead-step: «{action.id}» — effects "
                            f"{[f[0] for f in action.add]} not needed later")
    return problems


def dead_facts(scenario: Scenario, actions: dict) -> list[str]:
    """A starting fact that nothing reads and nothing says."""
    needed = {f[0] for step in scenario.steps
              for f in actions[step["action"]].requires}
    said = {line["fact"] for line in scenario.opening if "fact" in line}
    said |= {line.get("when", [None])[0] for line in scenario.opening}
    extra = {f[0] for f in scenario.start} - needed - said - {"at", "knows_where"}
    return [f"dead-fact: «{name}» affects nothing" for name in sorted(extra)]


def repeats(scene) -> list[str]:
    out = []
    for before, after in zip(scene.props, scene.props[1:]):
        if before.pred == after.pred and before.args == after.args:
            out.append(f"repeat: «{after.pred}» twice in a row")
    return out


def broken_slots(lang: Language, scene) -> list[str]:
    """A slot that was not filled: a curly brace is left in the text."""
    text = lang.render(scene, with_questions=False)
    return [f"unfilled-slot: «{text}»"] if "{" in text else []


def thin_text(lang: Language, scene) -> list[str]:
    """Sentences that add nothing: too short or repeated verbatim."""
    sentences = [s.strip() for s in
                 lang.render(scene, with_questions=False).split(". ") if s.strip()]
    out = []
    for sentence in sentences:
        if len(sentence.split()) < 2:
            out.append(f"short-sentence: «{sentence}»")
    seen = set()
    for sentence in sentences:
        if sentence in seen:
            out.append(f"same-sentence: «{sentence}» twice")
        seen.add(sentence)
    return out


def early_pronouns(lang: Language, scene) -> list[str]:
    """A pronoun before the name: the reader does not yet know who it is."""
    text = lang.render(scene, with_questions=False)
    names = {form for p in lang.names
             for key, form in p.items() if key != "gender"}
    words = re.sub("[«»“”„]", " ", text).split()
    pronouns = {v for table in ("subj", "obj", "gen", "genp", "dat")
                for v in lang.pronouns.get(table, {}).values()}
    seen_name = False
    for word in words:
        clean = word.strip(".,:!?")
        if clean in names:
            seen_name = True
        elif clean.lower() in pronouns and not seen_name:
            return [f"early-pronoun: «{clean}» before the first name"]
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
    print("clean" if not total else f"{total} findings")
    raise SystemExit(1 if total else 0)


if __name__ == "__main__":
    main()
